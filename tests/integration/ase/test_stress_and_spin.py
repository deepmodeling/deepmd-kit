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
from ase.calculators.calculator import (
    PropertyNotImplementedError,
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
    model = Mock(
        spec=DeepPot,
        has_spin=False,
        available_outputs=frozenset({"energy", "force", "virial"}),
    )
    model.get_type_map.return_value = ["H"]
    model.get_ntypes.return_value = 1
    virial = np.array([[1.0, 2.0, 3.0, 6.0, 5.0, 4.0, 9.0, 2.0, 7.0]])
    model.predict.return_value = {
        "energy": np.array([[0.0]]),
        "force": np.zeros((1, 1, 3)),
        "virial": virial,
    }

    calculator = DP(model)

    atoms = Atoms(
        "H",
        positions=[[0.0, 0.0, 0.0]],
        cell=[2.0, 2.0, 2.5],
        pbc=True,
        calculator=calculator,
    )

    np.testing.assert_allclose(
        atoms.get_stress(voigt=True),
        [-0.1, -0.5, -0.7, -0.3, -0.6, -0.4],
    )
    properties = atoms.get_properties(["energy", "forces", "stress"])
    np.testing.assert_array_equal(properties["stress"], atoms.get_stress())
    np.testing.assert_array_equal(properties["forces"], atoms.get_forces())
    assert properties["energy"] == atoms.get_potential_energy()
    # Symmetrizing stress must not discard diagnostic information from the
    # model: callers requesting the virial still receive the original tensor.
    np.testing.assert_array_equal(calculator.results["virial"], virial.reshape(3, 3))
    atoms.set_cell([[2, 2, 0], [2, 2, 0], [0, 0, 3]])
    with pytest.raises(ValueError, match="finite, nonzero cell volume"):
        atoms.get_stress()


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
        *,
        coords: np.ndarray,
        spin: np.ndarray,
        atom_types: np.ndarray,
        output: tuple[str, ...],
        **kwargs: object,
    ) -> dict[str, np.ndarray]:
        positions = coords.reshape(1, 3, 3)
        mask = (atom_types == 0).reshape(1, -1, 1)
        delta = (spin - target) * mask
        energy = (np.sum(positions**2) + np.sum(delta**2)) / 2
        values = {
            "energy": np.array([[energy]]),
            "force": -positions,
            "force_mag": -delta,
            "mask_mag": mask,
        }
        return {key: values[key] for key in output}

    model = Mock(
        spec=DeepPot,
        has_spin=True,
        available_outputs=frozenset({"energy", "force", "force_mag", "mask_mag"}),
    )
    model.predict.side_effect = evaluate
    model.get_ntypes.return_value = 2
    atoms.calc = DP(model, type_dict={"Fe": 0, "O": 1})
    properties = atoms.get_properties(["energy", "forces"])
    np.testing.assert_array_equal(properties["forces"], atoms.calc.results["forces"])
    assert "magnetic_forces" in atoms.calc.results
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

    packed = system.get_positions()
    atoms.calc.type_dict.update(Fe=1, O=0)
    with pytest.raises(ValueError, match="magnetic atoms changed"):
        system.get_positions()
    atoms.calc.type_dict.update(Fe=0, O=1)
    atoms.numbers[[0, 1]] = atoms.numbers[[1, 0]]
    with pytest.raises(ValueError, match="atomic order changed"):
        system.set_positions(packed)
    np.testing.assert_array_equal(atoms.get_initial_magnetic_moments(), moments)


def test_spin_reference_session_exposes_energy_and_mask_only() -> None:
    """A NumPy spin model provides energy and magnetic mask without NaN forces."""
    from ...cases.data.water import (
        six_atom_inputs,
        six_atom_spins,
    )
    from ...cases.paths import (
        DEPLOYMENT_INPUTS,
    )

    model_file = DEPLOYMENT_INPUTS / "deeppot_dpa_spin.yaml"
    coords, box, atom_types = six_atom_inputs()
    spins = six_atom_spins()
    with DeepPot(model_file) as potential:
        expected = potential.predict(
            coords, box, atom_types, spin=spins, output=("energy", "mask_mag")
        )
        type_map = potential.get_type_map()
        symbols = [type_map[index] for index in atom_types]
        for source in (model_file, potential):
            atoms = Atoms(
                symbols,
                positions=coords.reshape(-1, 3),
                cell=box.reshape(3, 3),
                pbc=True,
            )
            atoms.set_initial_magnetic_moments(spins.reshape(-1, 3))
            calc = DP(source)
            atoms.calc = calc
            assert calc.implemented_properties == [
                "energy",
                "free_energy",
                "magnetic_mask",
            ]
            np.testing.assert_allclose(
                atoms.get_potential_energy(), expected["energy"][0, 0]
            )
            np.testing.assert_array_equal(
                calc.get_property("magnetic_mask", atoms),
                expected["mask_mag"].reshape(-1).astype(bool),
            )
            assert set(calc.results) == {"energy", "free_energy", "magnetic_mask"}
            for prop in ("forces", "virial", "stress", "magnetic_forces"):
                with pytest.raises(PropertyNotImplementedError):
                    calc.get_property(prop, atoms)
            with pytest.raises(PropertyNotImplementedError):
                calc.calculate(atoms, properties=["energy", "forces", "virial"])
            with pytest.raises(ValueError, match="SpinFilter"):
                SpinFilter(atoms)
