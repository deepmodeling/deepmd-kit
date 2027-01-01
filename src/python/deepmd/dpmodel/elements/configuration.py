# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neutral-atom electron configurations and spin-resolved type embeddings."""

import numpy as np

from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
    atomic_number,
)

# The embedding orders subshells by principal quantum number n, then
# angular momentum l. Each of the 2l + 1 orbitals has two spin channels.
_SUBSHELLS = {
    (n, letter): 2 * ell + 1
    for n, shell in enumerate(("s", "sp", "spd", "spdf", "spdf", "spd", "sp"), 1)
    for ell, letter in enumerate(shell)
}
ECONF_DIM = 2 * sum(_SUBSHELLS.values())

# The Madelung order fills subshells by (n + l, n). These deviations encode
# the neutral-atom occupations used by the model, including the convention
# for superheavy elements. Each entry conserves the total electron count.
_FILLING_ORDER = sorted(
    _SUBSHELLS, key=lambda key: (key[0] + "spdf".index(key[1]), key[0])
)
_OCCUPATION_EXCEPTIONS = {
    "Cr": {(3, "d"): 5, (4, "s"): 1},
    "Cu": {(3, "d"): 10, (4, "s"): 1},
    "Nb": {(4, "d"): 4, (5, "s"): 1},
    "Mo": {(4, "d"): 5, (5, "s"): 1},
    "Ru": {(4, "d"): 7, (5, "s"): 1},
    "Rh": {(4, "d"): 8, (5, "s"): 1},
    "Pd": {(4, "d"): 10, (5, "s"): 0},
    "Ag": {(4, "d"): 10, (5, "s"): 1},
    "La": {(4, "f"): 0, (5, "d"): 1},
    "Ce": {(4, "f"): 1, (5, "d"): 1},
    "Gd": {(4, "f"): 7, (5, "d"): 1},
    "Pt": {(5, "d"): 9, (6, "s"): 1},
    "Au": {(5, "d"): 10, (6, "s"): 1},
    "Ac": {(5, "f"): 0, (6, "d"): 1},
    "Th": {(5, "f"): 0, (6, "d"): 2},
    "Pa": {(5, "f"): 2, (6, "d"): 1},
    "U": {(5, "f"): 3, (6, "d"): 1},
    "Np": {(5, "f"): 4, (6, "d"): 1},
    "Cm": {(5, "f"): 7, (6, "d"): 1},
    "Ds": {(6, "d"): 9, (7, "s"): 1},
    "Rg": {(6, "d"): 10, (7, "s"): 1},
}


def subshell_occupations(element: str) -> dict[tuple[int, str], int]:
    """Return neutral-atom electron counts keyed by (n, subshell letter)."""
    remaining = atomic_number(element)
    counts = {}
    for key in _FILLING_ORDER:
        counts[key] = min(remaining, 2 * _SUBSHELLS[key])
        remaining -= counts[key]
    counts.update(_OCCUPATION_EXCEPTIONS.get(element, {}))
    return counts


def orbital_populations(symbol: str) -> dict[tuple[int, str], np.ndarray]:
    """Fill each orbital before pairing electrons, listing paired orbitals first."""
    counts = subshell_occupations(symbol)
    orbitals = {}
    for key, width in _SUBSHELLS.items():
        occupied = min(width, counts[key])
        paired = counts[key] - occupied
        orbitals[key] = np.array(
            [2] * paired + [1] * (occupied - paired) + [0] * (width - occupied),
            dtype=np.int32,
        )
    return orbitals


def unpaired_electrons(type_map: list[str]) -> np.ndarray:
    """Return one unpaired electron per singly occupied orbital."""
    unknown = [name for name in type_map if name not in _UNPAIRED]
    if unknown:
        raise ValueError(
            f"Unknown element symbols for the isolated-atom reference: {unknown}."
        )
    return np.array([_UNPAIRED[name] for name in type_map], dtype=np.int64)


_ORBITALS = {
    symbol: np.concatenate(list(orbital_populations(symbol).values()))
    for symbol in PERIODIC_TABLE
}
_UNPAIRED = {name: np.count_nonzero(row == 1) for name, row in _ORBITALS.items()}

# Zero, one and two electrons correspond to two empty spin channels,
# a single occupied channel and two occupied channels, respectively.
_SPIN_CHANNELS = np.array([[-1, -1], [-1, 1], [1, 1]], dtype=np.int32)
electronic_configuration_embedding = {
    name: _SPIN_CHANNELS[row].reshape(-1) for name, row in _ORBITALS.items()
}
_SCALE = 1.0 / np.sqrt(ECONF_DIM)
normalized_electronic_configuration_embedding = {
    symbol: _SCALE * row for symbol, row in electronic_configuration_embedding.items()
}
