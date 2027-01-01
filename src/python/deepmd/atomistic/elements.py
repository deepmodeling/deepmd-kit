# SPDX-License-Identifier: LGPL-3.0-or-later
"""Chemical symbols and atomic numbers for element-indexed model data."""

# fmt: off
PERIODIC_TABLE: tuple[str, ...] = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al",
    "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
"""The 118 element symbols in atomic-number order."""
# fmt: on

_ATOMIC_NUMBERS = {symbol: z for z, symbol in enumerate(PERIODIC_TABLE, 1)}


def atomic_number(element: str) -> int:
    """Return the atomic number of an element symbol, starting at one."""
    if element not in _ATOMIC_NUMBERS:
        raise ValueError(
            f"Unknown chemical element symbol {element!r}; expected a periodic-table symbol."
        )
    return _ATOMIC_NUMBERS[element]


def sort_element_type(elements: list[str]) -> list[str]:
    """Order elements by atomic number, keeping other type names last in input order."""
    unknown = len(PERIODIC_TABLE) + 1
    return sorted(elements, key=lambda symbol: _ATOMIC_NUMBERS.get(symbol, unknown))
