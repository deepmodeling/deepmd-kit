# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE stress conventions and independent magnetic degrees of freedom."""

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

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    VIRIAL,
    ModelOutputs,
    QuantitySpec,
)
from deepmd.infer import (
    Session,
)
from deepmd.integrations.ase import (
    DP,
    SpinFilter,
)


def test_stress_symmetrizes_virial() -> None:
    """An asymmetric input distinguishes every off-diagonal Voigt component."""
    session = Mock(
        spec=Session,
        borrowed=False,
        type_map=("H",),
        input_specs={},
        output_specs={"energy": ENERGY, "force": FORCE, "virial": VIRIAL},
    )
    virial = np.array([[[1.0, 2.0, 3.0], [6.0, 5.0, 4.0], [9.0, 2.0, 7.0]]])
    session.predict.return_value = ModelOutputs(
        {"virial": virial},
        session.output_specs,
    )
    atoms = Atoms("H", cell=[2.0, 2.0, 2.5], pbc=True, calculator=DP(session))
    np.testing.assert_allclose(atoms.get_stress(), [-0.1, -0.5, -0.7, -0.3, -0.6, -0.4])
    assert session.predict.call_args.kwargs["outputs"] == ("virial",)
    np.testing.assert_array_equal(atoms.calc.get_property("virial", atoms), virial[0])
    atoms.cell[0, 0] *= 2
    assert atoms.get_stress()[3] == pytest.approx(-0.15)
    atoms.cell[0, 0] = 0
    with pytest.raises(ValueError, match="cell"):
        atoms.get_stress()


@pytest.mark.parametrize(
    ("relax_positions", "fix_fe"), [(False, False), (True, False), (True, True)]
)
def test_relax_magnetic_atoms(relax_positions: bool, fix_fe: bool) -> None:
    """Only the magnetic rows and unconstrained positions can relax."""
    atoms = Atoms(
        "OFeO",
        positions=[[0.2, 0, 0], [0.5, 0, 0], [0.8, 0, 0]],
        cell=[5, 5, 5],
        pbc=True,
    )
    if fix_fe:
        atoms.set_constraint(FixAtoms(indices=[1]))
    initial_positions = atoms.positions.copy()
    initial_moments = np.array([[0.4, -0.2, 0.1], [0, 0, 0], [-0.3, 0, 0]])
    target = np.array([0.1, 0.2, 0.6])
    atoms.set_initial_magnetic_moments(initial_moments)
    session = Mock(
        spec=Session,
        borrowed=False,
        type_map=("Fe", "O"),
        input_specs={"spin": QuantitySpec(("atom", "xyz"), "μB")},
        output_specs={"energy": ENERGY, "force": FORCE, "force_mag": MAGNETIC_FORCE},
    )

    def evaluate(frames: AtomicFrames, *, outputs: tuple[str, ...]) -> ModelOutputs:
        positions = frames.positions
        mask = frames.atom_types == 0
        delta = frames.conditions["spin"].values - target
        energy = (np.sum(positions**2) + np.sum(delta[mask] ** 2)) / 2
        values = {
            "energy": np.array([energy]),
            "force": -positions[None],
            "force_mag": -delta[None],
        }
        valid = {"force_mag": mask[None]} if "force_mag" in outputs else {}
        return ModelOutputs(
            {key: values[key] for key in outputs}, session.output_specs, valid
        )

    session.predict.side_effect = evaluate
    atoms.calc = DP(session)
    properties = atoms.get_properties(["energy", "forces"])
    np.testing.assert_array_equal(properties["forces"], atoms.calc.results["forces"])
    assert "magnetic_forces" not in atoms.calc.results
    magnetic = atoms.calc.get_property("magnetic_forces", atoms)
    np.testing.assert_array_equal(magnetic[[0, 2]], 0)
    system = SpinFilter(atoms, relax_positions=relax_positions)
    if fix_fe:
        session.borrowed = True
        session.predict.reset_mock()
        np.testing.assert_array_equal(system.get_forces()[1], 0)
        session.predict.assert_called_once()
    assert BFGS(system, logfile=None).run(fmax=1e-6, steps=100)
    if relax_positions:
        assert any(
            call.kwargs["outputs"] == ("force", "force_mag")
            for call in session.predict.call_args_list
        )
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


def test_spin_requires_vectors_and_applicable_rows() -> None:
    session = Mock(
        spec=Session,
        borrowed=False,
        type_map=("Fe",),
        input_specs={"spin": QuantitySpec(("atom", "xyz"), "μB")},
        output_specs={"energy": ENERGY, "force_mag": MAGNETIC_FORCE},
    )
    atoms = Atoms("Fe", magmoms=[1.0], calculator=DP(session))
    with pytest.raises(ValueError, match="three-component"):
        atoms.get_potential_energy()
    session.predict.assert_not_called()
    atoms.set_initial_magnetic_moments(None)
    atoms.set_initial_magnetic_moments([[1.0, 0, 0]])
    session.predict.return_value = ModelOutputs(
        {"energy": np.zeros(1), "force_mag": np.zeros((1, 1, 3))},
        session.output_specs,
        {"force_mag": np.array([[False]])},
    )
    with pytest.raises(ValueError, match="no atoms"):
        SpinFilter(atoms)
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_forces()
