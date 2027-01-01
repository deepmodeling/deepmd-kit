# SPDX-License-Identifier: LGPL-3.0-or-later
"""Closed-form reference energies for short-range repulsion."""

import math
from itertools import (
    combinations,
)

import numpy as np

BOHR = 0.5291772109
COULOMB = 14.3996
AMPLITUDES = (0.18175, 0.50986, 0.28022, 0.028171)
RATES = (3.1998, 0.94229, 0.4029, 0.20162)
# Nuclear charge and single-bond covalent radius in Å.
# Pyykkö and Atsumi, Chem. Eur. J. 15, 186 (2009), doi:10.1002/chem.200800987.
_ELEMENTS = {"H": (1, 0.32), "He": (2, 0.46), "O": (8, 0.63), "Ni": (28, 1.10)}


def zbl_series(zi: float, zj: float) -> tuple[np.ndarray, np.ndarray]:
    """Amplitudes in eV Å and decay rates in Å⁻¹ of the universal ZBL series."""
    a = 0.88534 * BOHR / (zi**0.23 + zj**0.23)
    return COULOMB * zi * zj * np.asarray(AMPLITUDES), np.asarray(RATES) / a


def series_derivative(amp: np.ndarray, rate: np.ndarray, r: float, n: int) -> float:
    r"""The n-th radial derivative of :math:`\sum_k A_k e^{-c_k r}/r` in closed form."""
    factor = sum(
        math.factorial(n) / math.factorial(n - k) * rate ** (n - k) / r ** (k + 1)
        for k in range(n + 1)
    )
    return float((-1) ** n * np.sum(amp * np.exp(-rate * r) * factor))


def truncated(amp: np.ndarray, rate: np.ndarray, r: float, end: float) -> float:
    """The series minus its cubic Taylor polynomial at ``end``; zero beyond."""
    if r >= end:
        return 0.0
    delta = r - end
    polynomial = sum(
        series_derivative(amp, rate, end, k) * delta**k / math.factorial(k)
        for k in range(4)
    )
    return series_derivative(amp, rate, r, 0) - polynomial


class ZBLReference:
    """Sum each unordered pair once in an open-boundary frame."""

    def __init__(self, type_map: list[str], truncation: float) -> None:
        self.charges = [_ELEMENTS[symbol][0] for symbol in type_map]
        radii = np.array([_ELEMENTS[symbol][1] for symbol in type_map])
        self.cutoff = truncation * (radii[:, None] + radii[None, :])

    def pair(self, r: float, i: int, j: int) -> float:
        """Evaluate a pair of types i and j at distance r in Å."""
        series = zbl_series(self.charges[i], self.charges[j])
        return truncated(*series, r, self.cutoff[i, j])

    def total(self, coord: np.ndarray, atype: np.ndarray) -> float:
        """Return the total energy in eV."""
        return sum(
            self.pair(float(np.linalg.norm(coord[i] - coord[j])), atype[i], atype[j])
            for i, j in combinations(range(len(atype)), 2)
        )
