# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for the ASE calculator adapter."""

from unittest.mock import (
    Mock,
)

import numpy as np
import pytest
from ase import (
    Atoms,
)
from ase.constraints import (
    FixAtoms,
)
from ase.optimize import (
    BFGS,
)

from deepmd.infer import (
    DeepPot,
)
from deepmd.integrations.ase import (
    DP,
    SpinFilter,
)


def test_stress_symmetrizes_flat_virial() -> None:
    """An asymmetric input distinguishes every off-diagonal Voigt component."""
    model = Mock(spec=DeepPot, has_spin=False)
    model.get_type_map.return_value = ["H"]
    virial = np.arange(1.0, 10.0).reshape(1, 9)
    model.predict.return_value = {
        "energy": np.array([[0.0]]),
        "force": np.zeros((1, 1, 3)),
        "virial": virial,
    }

    calculator = DP(model)

    atoms = Atoms(
        "H",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.eye(3) * 2.0,
        pbc=True,
        calculator=calculator,
    )

    np.testing.assert_allclose(
        atoms.get_stress(voigt=True),
        -np.array([1.0, 5.0, 9.0, 7.0, 5.0, 3.0]) / atoms.get_volume(),
    )
    # Symmetrizing stress must not discard diagnostic information from the
    # model: callers requesting the virial still receive the original tensor.
    np.testing.assert_array_equal(calculator.results["virial"], virial.reshape(3, 3))


@pytest.mark.parametrize(
    ("relax_positions", "fix_fe"), [(False, False), (True, False), (True, True)]
)
def test_relax_magnetic_atoms(relax_positions: bool, fix_fe: bool) -> None:
    atoms = Atoms(
        "OFeO",
        positions=[[0.2, 0, 0], [0.5, 0, 0], [0.8, 0, 0]],
        cell=[5, 5, 5],
        pbc=True,
    )
    if fix_fe:
        atoms.set_constraint(FixAtoms(indices=[1]))
    initial_positions = atoms.positions.copy()
    initial_moments = np.array([[0.4, -0.2, 0.1], [0.3, 0.5, 0.2], [-0.3, 0, 0]])
    target = np.array([0.1, 0.2, 0.6])
    atoms.set_initial_magnetic_moments(initial_moments)

    def evaluate(
        *, coords: np.ndarray, spin: np.ndarray, **kwargs: object
    ) -> dict[str, np.ndarray]:
        positions = coords.reshape(1, 3, 3)
        mask = np.array([[[False], [True], [False]]])
        delta = (spin - target) * mask
        energy = (np.sum(positions**2) + np.sum(delta**2)) / 2
        return {
            "energy": np.array([[energy]]),
            "force": -positions,
            "force_mag": -delta,
            "mask_mag": mask,
        }

    model = Mock(spec=DeepPot, has_spin=True)
    model.predict.side_effect = evaluate
    atoms.calc = DP(model, type_dict={"Fe": 0, "O": 1})
    system = SpinFilter(atoms, relax_positions=relax_positions)
    assert BFGS(system, logfile=None).run(fmax=1e-6, steps=100)

    moments = atoms.get_initial_magnetic_moments()
    np.testing.assert_allclose(moments[1], target, atol=1e-6)
    np.testing.assert_array_equal(moments[[0, 2]], initial_moments[[0, 2]])
    if fix_fe:
        np.testing.assert_array_equal(atoms.positions[1], initial_positions[1])
        np.testing.assert_allclose(atoms.positions[[0, 2]], 0, atol=1e-6)
    else:
        np.testing.assert_allclose(
            atoms.positions, 0 if relax_positions else initial_positions, atol=1e-6
        )
