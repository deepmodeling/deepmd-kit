# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical response of a checkpoint through ASE."""

import numpy as np
import pytest
from ase import (
    Atoms,
)
from ase.calculators.calculator import (
    PropertyNotImplementedError,
)
from ase.neighborlist import (
    NewPrimitiveNeighborList,
)

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.integrations.ase import (
    DP,
)
from tests.cases.compositions.long_range import (
    _mesh_boundary_model,
)
from tests.cases.data.paths import (
    REFERENCE,
)


def test_shear_at_fixed_fractional_coordinates() -> None:
    """Voigt yz stress is the energy response to engineering shear per volume."""
    atoms = Atoms(
        "NC",
        positions=[[1.1, 0.8, 0.5], [0, 0, 0]],
        cell=[[12, 0, 0], [0.2, 12, 0], [0, 0, 12]],
        pbc=True,
    )
    path = REFERENCE / "pt_expt" / "hybrid.pt"
    with infer.open_session(path, device="cpu") as session:
        atoms.calc = DP(session)
        expected = session.predict(
            AtomicFrames(atoms.positions, [1, 0], pbc=True, cell=atoms.cell.array),
            outputs=("energy", "force", "virial"),
        )
        energy = atoms.get_potential_energy()
        assert energy == pytest.approx(expected["energy"][0])
        assert atoms.get_potential_energy(force_consistent=True) == energy
        assert set(atoms.calc.results) == {"energy", "free_energy"}
        np.testing.assert_allclose(atoms.get_forces(), expected["force"][0])
        response = atoms.get_stress()[3] * atoms.get_volume()
        assert abs(response) > 1e-5
        assert response == pytest.approx(-expected["virial"][0, 1, 2])
        cell = atoms.cell.copy()
        for step in (1e-4, 1e-5):
            delta = np.zeros((3, 3))
            delta[1, 2] = delta[2, 1] = step / 2
            atoms.set_cell(cell @ (np.eye(3) + delta), scale_atoms=True)
            plus = atoms.get_potential_energy()
            atoms.set_cell(cell @ (np.eye(3) - delta), scale_atoms=True)
            minus = atoms.get_potential_energy()
            assert (plus - minus) / (2 * step) == pytest.approx(response, abs=1e-8)
        atoms.pbc = [True, True, False]
        with pytest.raises(ValueError, match="fully periodic"):
            atoms.get_forces()
        atoms.pbc = False
        atoms.cell[:] = 0
        with pytest.raises(PropertyNotImplementedError):
            atoms.get_stress()
        assert np.isfinite(atoms.calc.get_property("virial", atoms)).all()
        assert "stress" not in atoms.calc.results


def test_explicit_neighbor_list() -> None:
    """A short one-way list must cover the whole potential after each rebuild."""
    path = REFERENCE / "pt_expt" / "hybrid.pt"
    atoms = Atoms("CN", positions=[[0, 0, 0], [1.25, 0, 0]], cell=[12] * 3, pbc=True)
    neighbors = NewPrimitiveNeighborList(0.5, bothways=False)
    with infer.open_session(path, device="cpu") as session:
        calc = DP(session, neighbor_list=neighbors)
        for periodic in (True, False):
            atoms.pbc = periodic
            atoms.calc = DP(session)
            expected = atoms.get_forces()
            atoms.calc = calc
            np.testing.assert_allclose(atoms.get_forces(), expected, atol=1e-10)
        assert neighbors.nupdates == 2


def test_ase_candidates_preserve_mesh_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    """ASE can reuse its local list while the physical PME mesh changes."""
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    atoms = Atoms("OH", positions=[[1, 1, 1], [3, 1, 1]], cell=[9, 8, 8], pbc=True)
    neighbors = NewPrimitiveNeighborList(1.5)
    with infer.open_session(_mesh_boundary_model(), device="cpu") as session:
        atoms.calc = DP(session, neighbor_list=neighbors)
        small = atoms.get_potential_energy()
        atoms.cell[0, 0] += 2**-25
        large = atoms.get_potential_energy()
        assert abs(large - small) > 1e-6
        atoms.cell[1] = [8e7, 8, 0]
        with pytest.raises(ValueError, match="nearly singular"):
            atoms.get_potential_energy()
        assert neighbors.nupdates == 1
