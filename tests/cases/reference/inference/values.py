# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed water inputs and independent predictions in frame and site order."""

import json

import numpy as np

from tests.cases.data.paths import (
    INFERENCE,
)


def inference_reference() -> dict:
    """Read the independent CPU float64 predictions from ff78ea256.

    The generator inputs and seeds define the test systems. Atom-major
    energies, forces and virials use eV, eV/angstrom and eV, respectively.
    """
    return json.loads((INFERENCE / "inference_reference.json").read_bytes())


class Result:
    """Test results.

    Parameters
    ----------
    data : dict
        Dictionary containing the results.

    Attributes
    ----------
    atype : np.ndarray
        The atomic types.
    nloc : int
        The number of atoms.
    coord : np.ndarray
        The atomic coordinates.
    box : np.ndarray or None
        The simulation box.
    atomic_energy : np.ndarray
        The atomic energies.
    energy : np.ndarray
        The total energy.
    force : np.ndarray
        The atomic forces.
    atomic_virial : np.ndarray
        The atomic virials.
    virial : np.ndarray
        The total virial.
    """

    def __init__(self, data: dict) -> None:
        self.atype = np.array(data["atype"], dtype=np.int64)
        self.nloc = self.atype.size
        self.coord = np.array(data["coord"], dtype=np.float64).reshape(self.nloc, 3)
        if data["box"] is not None:
            self.box = np.array(data["box"], dtype=np.float64).reshape(3, 3)
        else:
            self.box = None
        if "fparam" in data:
            self.fparam = np.array(data["fparam"], dtype=np.float64).ravel()
        else:
            self.fparam = None
        if "aparam" in data:
            self.aparam = np.array(data["aparam"], dtype=np.float64).reshape(
                self.nloc, -1
            )
        else:
            self.aparam = None
        self.atomic_energy = np.array(data["atomic_energy"], dtype=np.float64).reshape(
            1, self.nloc
        )
        self.energy = np.asarray(
            data.get("energy", self.atomic_energy.sum(axis=1))
        ).reshape(1)
        self.force = np.array(data["force"], dtype=np.float64).reshape(1, self.nloc, 3)
        self.atomic_virial = np.array(data["atomic_virial"], dtype=np.float64).reshape(
            1, self.nloc, 3, 3
        )
        self.virial = np.asarray(
            data.get("virial", self.atomic_virial.sum(axis=1))
        ).reshape(1, 3, 3)
        if "descriptor" in data:
            self.descriptor = np.array(data["descriptor"], dtype=np.float64).reshape(
                self.nloc, -1
            )
        else:
            self.descriptor = None

        if "fit_ll" in data:
            self.fit_ll = np.array(data["fit_ll"], dtype=np.float64).reshape(
                self.nloc, -1
            )
        else:
            self.fit_ll = None


class Case:
    """Test case.

    Parameters
    ----------
    key : str
        The identifier of the water model.
    """

    def __init__(self, key: str) -> None:
        filename = {
            "se_e2_a": "se_a_case.json",
            "fparam_aparam": "fparam_aparam_case.json",
        }[key]
        config = json.loads((INFERENCE / filename).read_bytes())
        assert config["key"] == key
        self.type_map = config["type_map"]
        self.key = config["key"]
        self.places = config["places"]
        self.feature_places = config.get("feature_places", self.places)
        self.filename = INFERENCE / config["filename"]
        self.results = []
        for frame in config["results"]:
            if "reference" in frame:
                frame.update(inference_reference()[self.key][frame["reference"]])
            self.results.append(Result(frame))
