# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent regression tests for the ASE calculator adapter."""

from unittest.mock import (
    Mock,
    patch,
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

from deepmd.calculator import (
    DP,
    SpinFilter,
)


def test_stress_symmetrizes_flat_virial() -> None:
    """Convert the model virial to ASE's symmetric Voigt stress convention.

    Real DeePMD models normally produce an already-symmetric total virial, so
    the existing integration tests could not detect that transposing its flat
    nine-component representation was a no-op.  An intentionally asymmetric
    mock output makes each off-diagonal average independently observable.
    """
    model = Mock()
    model.has_spin = False
    model.get_type_map.return_value = ["H"]
    model.get_ntypes.return_value = 1
    virial = np.arange(1.0, 10.0).reshape(1, 9)
    model.eval.return_value = (
        np.array([[0.0]]),
        np.zeros((1, 1, 3)),
        virial,
    )

    with patch("deepmd.calculator.DeepPot", return_value=model):
        calculator = DP("unused-model")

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

    def evaluate(*, coords, spin, **kwargs):
        positions = coords.reshape(1, 3, 3)
        mask = np.array([[[False], [True], [False]]])
        delta = (spin - target) * mask
        energy = (np.sum(positions**2) + np.sum(delta**2)) / 2
        return np.array([[energy]]), -positions, np.zeros((1, 9)), -delta, mask

    with patch("deepmd.calculator.DeepPot") as factory:
        factory.return_value.has_spin = True
        factory.return_value.eval.side_effect = evaluate
        atoms.calc = DP("spin.pt2", type_dict={"Fe": 0, "O": 1})
        system = SpinFilter(atoms, relax_positions=relax_positions)
        converged = BFGS(system, logfile=None).run(fmax=1e-6, steps=100)
        assert converged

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


@pytest.mark.parametrize("key", ["fparam", "aparam", "charge_spin"])
def test_cached_model_inputs(key: str) -> None:
    """Changing a model input at fixed positions invalidates all results."""

    def evaluate(**kwargs):
        value = kwargs[key]
        energy = 0.0 if value is None else np.sum(value)
        return np.array([[energy]]), np.full((1, 1, 3), energy), np.zeros((1, 9))

    with patch("deepmd.calculator.DeepPot") as factory:
        model = factory.return_value
        model.has_spin = False
        model.eval.side_effect = evaluate
        atoms = Atoms("H", calculator=DP("unused-model", type_dict={"H": 0}))

    assert atoms.get_potential_energy() == 0.0
    atoms.info[key] = np.array([[1.0, 0.0]])
    assert atoms.get_potential_energy() == 1.0
    atoms.info[key][0, 1] = 2.0
    np.testing.assert_array_equal(atoms.get_forces(), [[3.0, 3.0, 3.0]])
    atoms.info["label"] = "unrelated metadata"
    atoms.info[key] = atoms.info[key].copy()
    assert atoms.get_potential_energy() == 3.0
    assert model.eval.call_count == 3
    atoms.info[key] = [[2.0, 2.0]]
    assert atoms.get_potential_energy() == 4.0
    del atoms.info[key]
    assert atoms.get_potential_energy() == 0.0


def test_cached_type_mapping() -> None:
    with patch("deepmd.calculator.DeepPot") as factory:
        model = factory.return_value
        model.has_spin = False
        model.eval.return_value = (
            np.zeros((1, 1)),
            np.zeros((1, 1, 3)),
            np.zeros((1, 9)),
        )
        atoms = Atoms("H", calculator=DP("unused-model", type_dict={"H": 0}))

    atoms.get_potential_energy()
    atoms.calc.type_dict["H"] = 1
    atoms.get_forces()
    np.testing.assert_array_equal(model.eval.call_args.kwargs["atom_types"], [1])


@pytest.mark.parametrize("key", ["fparam", "aparam", "charge_spin"])
def test_cached_model_inputs_after_get_atoms(key: str) -> None:
    """In-place edits on get_atoms() or self.atoms.copy() invalidate the cache."""

    def evaluate(**kwargs):
        value = kwargs[key]
        energy = 0.0 if value is None else np.sum(value)
        return np.array([[energy]]), np.full((1, 1, 3), energy), np.zeros((1, 9))

    with patch("deepmd.calculator.DeepPot") as factory:
        model = factory.return_value
        model.has_spin = False
        model.eval.side_effect = evaluate
        atoms = Atoms("H", calculator=DP("unused-model", type_dict={"H": 0}))

    atoms.info[key] = np.array([[1.0, 0.0]])
    assert atoms.get_potential_energy() == 1.0
    assert model.eval.call_count == 1

    # get_atoms() must detach tracked model inputs so editing them in place
    # neither mutates calc.atoms.info nor causes a false cache hit.
    returned = atoms.calc.get_atoms()
    assert returned.info[key] is not atoms.calc.atoms.info[key]
    returned.info[key][0, 1] = 2.0
    np.testing.assert_array_equal(atoms.calc.atoms.info[key], [[1.0, 0.0]])
    assert atoms.get_potential_energy() == 1.0
    assert model.eval.call_count == 1
    assert returned.get_potential_energy() == 3.0
    assert model.eval.call_count == 2

    # Even if a caller bypasses get_atoms() via calc.atoms.copy() (which
    # shallow-copies info in ASE), the private snapshot still detects edits.
    aliased = atoms.calc.atoms.copy()
    aliased.info[key][0, 1] = 5.0
    aliased.calc = atoms.calc
    assert aliased.get_potential_energy() == 6.0
    assert model.eval.call_count == 3

    # reset() clears the snapshot and forces a fresh evaluation.
    atoms.calc.reset()
    assert atoms.calc._cached_model_info == {}
    assert atoms.get_potential_energy() == 1.0
    assert model.eval.call_count == 4


def test_cached_spin_after_get_atoms() -> None:
    """In-place edits to initial_magmoms on get_atoms() invalidate the cache."""

    def evaluate(*, spin, **kwargs):
        energy = float(np.sum(spin))
        return (
            np.array([[energy]]),
            np.zeros((1, 1, 3)),
            np.zeros((1, 9)),
            np.zeros((1, 1, 3)),
            np.array([[[True]]]),
        )

    with patch("deepmd.calculator.DeepPot") as factory:
        model = factory.return_value
        model.has_spin = True
        model.eval.side_effect = evaluate
        atoms = Atoms("Fe", calculator=DP("spin.pt2", type_dict={"Fe": 0}))

    atoms.set_initial_magnetic_moments([[1.0, 0.0, 0.0]])
    assert atoms.get_potential_energy() == 1.0
    assert model.eval.call_count == 1

    returned = atoms.calc.get_atoms()
    returned.arrays["initial_magmoms"][0, 1] = 2.0
    assert returned.get_potential_energy() == 3.0
    assert model.eval.call_count == 2
