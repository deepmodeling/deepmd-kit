# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic and joint position relaxation in ASE."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
from ase.calculators.singlepoint import (
    SinglePointCalculator,
)
from ase.filters import (
    Filter,
)

if TYPE_CHECKING:
    from ase import (
        Atoms,
    )


class SpinFilter(Filter):
    """Relax magnetic moments and optionally atomic positions at fixed cell.

    In joint mode, fmax bounds both maximum vector norms: atomic force in
    eV/angstrom and magnetic force in eV/μB. Rebuild the
    filter and optimizer whenever the set of magnetic atoms changes.
    """

    def __init__(self, atoms: Atoms, *, relax_positions: bool = False) -> None:
        implemented = set(getattr(atoms.calc, "implemented_properties", ()))
        required = {"magnetic_mask", "magnetic_forces"}
        if relax_positions:
            required.add("forces")
        if not required <= implemented:
            raise ValueError(
                "SpinFilter requires a spin-aware calculator with derivative support."
            )
        mask = atoms.calc.get_property("magnetic_mask", atoms)
        if not np.any(mask):
            raise ValueError("The model marks no atoms in this structure as magnetic.")
        super().__init__(atoms, mask=mask)
        self._ncoords = len(atoms) if relax_positions else 0
        self._numbers = atoms.numbers.copy()
        self._cell = atoms.cell.copy()

    def __len__(self) -> int:
        return self._ncoords + super().__len__()

    def _active_results(self) -> dict[str, Any]:
        """Read one calculation for the active rows and both force arrays."""
        if not np.array_equal(self.atoms.numbers, self._numbers):
            raise ValueError(
                "The atomic order changed. Rebuild the SpinFilter and optimizer."
            )
        if not np.array_equal(self.atoms.cell, self._cell):
            raise ValueError("The cell changed. Rebuild the SpinFilter and optimizer.")
        calc = self.atoms.calc
        names = ("magnetic_mask", "magnetic_forces")
        if self._ncoords:
            names += ("forces",)
        if calc.calculation_required(self.atoms, names):
            calc.calculate(self.atoms, properties=names)
        mask = calc.results["magnetic_mask"]
        if not np.array_equal(mask, self.index):
            raise ValueError(
                "The magnetic atoms changed. Rebuild the SpinFilter and optimizer."
            )

        return calc.results

    def get_positions(self) -> np.ndarray:
        self._active_results()
        moments = self.atoms.get_initial_magnetic_moments()[self.index]
        if self._ncoords:
            return np.concatenate((self.atoms.get_positions(), moments))
        return moments

    def set_positions(self, positions: np.ndarray, **kwargs: Any) -> None:
        self._active_results()
        if self._ncoords:
            self.atoms.set_positions(positions[: self._ncoords], **kwargs)
        moments = self.atoms.get_initial_magnetic_moments()
        moments[self.index] = positions[self._ncoords :]
        self.atoms.set_initial_magnetic_moments(moments)

    positions = property(get_positions, set_positions)

    def get_forces(self, apply_constraint: bool = True, md: bool = False) -> np.ndarray:
        results = self._active_results()
        magnetic = results["magnetic_forces"][self.index]
        if not self._ncoords:
            return magnetic
        forces = results["forces"]
        if self.atoms.constraints and apply_constraint:
            # ASE applies position constraints to a force snapshot. Asking the
            # live calculator again could mix two evaluations of borrowed weights.
            snapshot = self.atoms.copy()
            snapshot.calc = SinglePointCalculator(snapshot, forces=forces)
            forces = snapshot.get_forces(md=md)
        return np.concatenate((forces, magnetic))
