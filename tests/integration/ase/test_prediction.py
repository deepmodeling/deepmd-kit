# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared energy predictions in ASE and dpdata."""

from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import dpdata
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

from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
)
from deepmd.export.serialization import (
    export_model_record,
    serialize_from_file,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.integrations.ase import (
    DP,
)

from ...cases.deployment.case import (
    Case,
    Result,
    get_cases,
)


def _atoms(case: Case, frame: Result, calculator: DP) -> Atoms:
    return Atoms(
        np.array(case.type_map)[frame.atype].tolist(),
        positions=frame.coord,
        cell=frame.box,
        calculator=calculator,
        info={"fparam": frame.fparam, "aparam": frame.aparam},
        pbc=frame.box is not None,
    )


def _dpdata_system(case: Case, frame: Result) -> tuple[dpdata.System, np.ndarray]:
    """Build a dpdata system with reversed atom names to verify remapping."""
    types = case.ntypes - 1 - frame.atype
    cell = (
        np.zeros((3, 3), dtype=np.float64)
        if frame.box is None
        else np.asarray(frame.box, dtype=np.float64).reshape(3, 3)
    )
    system = dpdata.System(
        data={
            "coords": frame.coord[None, ...],
            "cells": cell[None, ...],
            "orig": np.zeros(3),
            "atom_types": types.copy(),
            "atom_names": case.type_map[::-1],
            "atom_numbs": np.bincount(types).tolist(),
            "nopbc": frame.box is None,
        }
    )
    return system, types


def _check_labels(case: Case, frame: Result, potential: DeepPot) -> None:
    system, types = _dpdata_system(case, frame)
    system.data["charge"] = np.zeros((1, len(types)))
    labels = system.predict(potential, driver="dp")
    for name in ("coords", "cells", "atom_types"):
        assert not np.shares_memory(labels[name], system[name])
    for data in (labels, system):
        assert data["atom_names"] == case.type_map[::-1]
        np.testing.assert_array_equal(data["atom_types"], types)
    np.testing.assert_almost_equal(labels["energies"], frame.energy, case.places)
    np.testing.assert_almost_equal(labels["forces"][0], frame.force, case.places)
    np.testing.assert_almost_equal(
        labels["virials"][0], frame.virial.reshape(3, 3), case.places
    )


@pytest.mark.parametrize("key", ["se_e2_a", "fparam_aparam"])
def test_predict_reference_systems(key: str) -> None:
    """One predictor handles ASE frames and dpdata's reversed type map."""
    case = get_cases()[key]
    neighbors = (
        NewPrimitiveNeighborList(case.rcut, bothways=True) if key == "se_e2_a" else None
    )
    with DeepPot(case.get_model(".pte"), neighbor_list=neighbors) as potential:
        calculator = DP(potential)
        assert calculator.dp is potential
        for frame in case.results:
            atoms = _atoms(case, frame, calculator)
            np.testing.assert_almost_equal(
                atoms.get_potential_energy(), frame.energy[0], case.places
            )
            np.testing.assert_almost_equal(atoms.get_forces(), frame.force, case.places)
            if case.dim_fparam or case.dim_aparam:
                system, _ = _dpdata_system(case, frame)
                system.data.update(fparam=frame.fparam[None], aparam=frame.aparam[None])
                with pytest.raises(ValueError, match=r"DeepPot\.predict.*fparam"):
                    system.predict(potential, driver="dp")
            else:
                _check_labels(case, frame, potential)


def test_dpdata_frame_conditions() -> None:
    """Only the occupied, fixed species participate in the model lookup."""
    case = get_cases()["se_e2_a"]
    system, types = _dpdata_system(case, case.results[0])
    pair = system + system
    with DeepPot(case.get_model(".pte")) as potential:
        for field, values in (
            ("charge_spin", np.array([[0, 1], [1, 2]])),
            ("charge", 1),
            ("multiplicity", np.array([1, 2])),
            ("real_atom_types", np.stack((types, 1 - types))),
        ):
            pair.data[field] = values
            with pytest.raises(ValueError, match=rf"DeepPot\.predict.*{field}"):
                pair.predict(potential, driver="dp")
            np.testing.assert_array_equal(pair["atom_types"], types)
            np.testing.assert_array_equal(pair.data.pop(field), values)

        hydrogen = system.remove_atom_names("O")
        natoms = hydrogen.get_natoms()
        expected = potential.predict(
            hydrogen["coords"], hydrogen["cells"], [1] * natoms, output="energy"
        )
        labels = hydrogen.predict(potential, driver="dp")
        for data in (hydrogen, labels):
            assert data["atom_names"] == ["H"]
            assert data["atom_numbs"] == [natoms]
            np.testing.assert_array_equal(data["atom_types"], 0)
        np.testing.assert_allclose(labels["energies"], expected["energy"].ravel())

        hydrogen["atom_names"][0] = "C"
        assert labels["atom_names"] == ["H"]
        with pytest.raises(ValueError, match="Atom type 'C'"):
            hydrogen.predict(potential, driver="dp")


def test_reference_capabilities() -> None:
    """ASE reads NumPy energies and both clients reject unavailable derivatives."""
    case = get_cases()["se_e2_a"]
    dp_path = case.get_model(".dp")
    live_numpy = deserialize_model(load_dp_model(dp_path))

    frame = next(frame for frame in case.results if frame.box is not None)
    system, _ = _dpdata_system(case, frame)
    for source in (dp_path, DeepPot(live_numpy)):
        calc = DP(source)
        atoms = _atoms(case, frame, calc)
        assert calc.implemented_properties == ["energy", "free_energy"]
        with mock.patch.object(calc.dp, "predict", wraps=calc.dp.predict) as evaluate:
            with pytest.raises(NotImplementedError, match="NumPy reference"):
                system.predict(source, driver="dp")
            for prop in ("forces", "virial", "stress"):
                with pytest.raises(PropertyNotImplementedError):
                    calc.get_property(prop, atoms)
            with pytest.raises(PropertyNotImplementedError):
                calc.calculate(atoms, properties=["energy", "forces", "virial"])
            evaluate.assert_not_called()
        # Rejection must leave the caller's predictor available for ASE.
        np.testing.assert_almost_equal(
            atoms.get_potential_energy(), frame.energy[0], case.places
        )
        np.testing.assert_almost_equal(
            atoms.get_potential_energy(force_consistent=True),
            frame.energy[0],
            case.places,
        )
        assert set(calc.results) == {"energy", "free_energy"}
        calc.dp.close()


def test_frame_derivatives_without_atomic_virial(tmp_path: Path) -> None:
    """Both clients can use a frame virial without an atomic decomposition."""
    case = get_cases()["se_e2_a"]
    no_av_path = tmp_path / "se_e2_a_no_av.pte"
    export_model_record(
        str(no_av_path),
        serialize_from_file(case.get_model(".pte")),
        do_atomic_virial=False,
    )
    with DeepPot(no_av_path) as potential:
        calculator = DP(potential)
        for frame in case.results:
            _check_labels(case, frame, potential)
            if frame.box is not None:
                atoms = _atoms(case, frame, calculator)
                virial = frame.virial.reshape(3, 3)
                stress = -0.5 * (virial + virial.T) / atoms.get_volume()
                np.testing.assert_almost_equal(
                    atoms.get_stress(voigt=False), stress, case.places
                )
                np.testing.assert_almost_equal(
                    atoms.get_forces(), frame.force, case.places
                )
