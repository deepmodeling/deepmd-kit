# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE stress conventions and independent magnetic degrees of freedom."""

from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import numpy as np
import pytest
import torch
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

from deepmd import (
    deploy,
    execution,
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
from tests.cases.data import (
    nio,
)
from tests.cases.model_inputs.dpa4c import (
    native_spin_config,
)
from tests.support.checkpoint.writing import (
    _write_checkpoint,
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


@pytest.mark.cpu_ci
def test_spin_energy_without_derivatives(tmp_path: Path) -> None:
    """An energy-only program retains spin dependence but cannot drive relaxation."""
    source = _write_checkpoint(tmp_path / "nio.pt", native_spin_config())
    atoms = Atoms(
        "Ni3O3",
        positions=nio.COORDS[0],
        magmoms=nio.SPINS[0],
        calculator=DP(source, device="cpu"),
    )
    energy = atoms.get_potential_energy()
    unpolarized = atoms.copy()
    unpolarized.set_initial_magnetic_moments(np.zeros_like(nio.SPINS[0]))
    unpolarized.calc = atoms.calc
    baseline = unpolarized.get_potential_energy()
    assert abs(energy - baseline) > 1e-9
    oxygen = atoms[3:]
    oxygen.calc = atoms.calc
    assert np.isfinite(oxygen.get_potential_energy())
    mask = oxygen.calc.get_property("magnetic_mask", oxygen)
    np.testing.assert_array_equal(mask, [False, False, False])
    with pytest.raises(ValueError, match="no atoms"):
        SpinFilter(oxygen)

    request = execution.Request(("energy",))
    target = execution.Target(torch.device("cpu"))
    artifact = deploy.freeze(
        source, tmp_path / "energy.pt2", entries=((request, target),)
    )
    atoms.calc = DP(artifact.path, device="cpu")
    assert set(atoms.calc.implemented_properties) == {"energy", "free_energy"}
    for name in ("forces", "stress", "virial", "magnetic_forces", "magnetic_mask"):
        with pytest.raises(PropertyNotImplementedError):
            atoms.calc.get_property(name, atoms)
    with pytest.raises(PropertyNotImplementedError):
        atoms.calc.calculate(atoms, properties=["energy", "forces"])
    unpolarized.calc = atoms.calc
    for structure, expected in ((atoms, energy), (unpolarized, baseline)):
        actual = structure.get_potential_energy()
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-11)
        assert structure.get_potential_energy(force_consistent=True) == actual
    with pytest.raises(ValueError, match="derivative support"):
        SpinFilter(atoms)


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
