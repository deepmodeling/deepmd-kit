# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared energy predictions in ASE and dpdata."""

import dpdata
import numpy as np
import pytest
from ase import (
    Atoms,
)
from ase.neighborlist import (
    NewPrimitiveNeighborList,
)

from deepmd.infer import (
    DeepPot,
)
from deepmd.integrations.ase import (
    DP,
)

from ...cases.deployment.case import (
    get_cases,
)


@pytest.mark.parametrize(("key", "places"), [("se_e2_a", 12), ("fparam_aparam", 7)])
def test_predict_reference_systems(key: str, places: int) -> None:
    """One predictor handles ASE frames and dpdata's reversed type map."""
    case = get_cases()[key]
    neighbors = (
        NewPrimitiveNeighborList(case.rcut, bothways=True) if key == "se_e2_a" else None
    )
    with DeepPot(case.get_model(".pte"), neighbor_list=neighbors) as potential:
        calculator = DP(potential)
        assert calculator.dp is potential
        for frame in case.results:
            atoms = Atoms(
                np.array(case.type_map)[frame.atype].tolist(),
                positions=frame.coord,
                cell=frame.box,
                calculator=calculator,
                info={"fparam": frame.fparam, "aparam": frame.aparam},
                pbc=frame.box is not None,
            )
            np.testing.assert_almost_equal(
                atoms.get_potential_energy(), frame.energy[0], places
            )
            np.testing.assert_almost_equal(atoms.get_forces(), frame.force, places)
            if case.dim_fparam or case.dim_aparam:
                continue
            types = case.ntypes - 1 - frame.atype
            system = dpdata.System(
                data={
                    "coords": frame.coord[None, ...],
                    "cells": atoms.cell.array[None, ...],
                    "orig": np.zeros(3),
                    "atom_types": types.copy(),
                    "atom_names": case.type_map[::-1],
                    "atom_numbs": np.bincount(types).tolist(),
                    "nopbc": frame.box is None,
                }
            )
            labels = system.predict(potential, driver="dp")
            for data in (labels, system):
                assert data["atom_names"] == case.type_map[::-1]
                np.testing.assert_array_equal(data["atom_types"], types)
            np.testing.assert_almost_equal(labels["energies"], frame.energy, places)
            np.testing.assert_almost_equal(labels["forces"][0], frame.force, places)
            np.testing.assert_almost_equal(
                labels["virials"][0], frame.virial.reshape(3, 3), places
            )
