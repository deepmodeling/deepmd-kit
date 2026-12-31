# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed deployment models and independent predictions.

Each frame supplies atom types, coordinates, a cell or null, atomic energies,
forces and atomic virials. Frame and atom parameters and internal features
are optional.
"""

import tempfile
from functools import (
    lru_cache,
)
from pathlib import (
    Path,
)

import numpy as np
import yaml

from deepmd.dpmodel.serialization import (
    load_dp_model,
    save_dp_model,
)

from ..paths import (
    DEPLOYMENT_EXPECTED,
    DEPLOYMENT_INPUTS,
)
from .expected import (
    inference_reference,
)
from .generators.gen_common import (
    export_yaml,
)

tempdir = tempfile.TemporaryDirectory(prefix="deepmd_test_models_")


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
            self.nloc, 1
        )
        self.energy = np.asarray(data.get("energy", self.atomic_energy.sum(axis=0)))
        self.force = np.array(data["force"], dtype=np.float64).reshape(self.nloc, 3)
        self.atomic_virial = np.array(data["atomic_virial"], dtype=np.float64).reshape(
            self.nloc, 9
        )
        self.virial = np.asarray(data.get("virial", self.atomic_virial.sum(axis=0)))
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
    filename : Path
        The reference case in the deployment expected-results directory.
    """

    def __init__(self, filename: Path) -> None:
        with filename.open() as file:
            config = yaml.safe_load(file)
        self.key = config["key"]
        self.places = config["places"]
        self.feature_places = config.get("feature_places", self.places)
        self.filename = str(DEPLOYMENT_INPUTS / config["filename"])
        self.results = []
        for frame in config["results"]:
            if "reference" in frame:
                frame.update(inference_reference()[self.key][frame["reference"]])
            self.results.append(Result(frame))
        self.ntypes = config["ntypes"]
        self.rcut = config["rcut"]
        self.type_map = config["type_map"]
        self.dim_fparam = config["dim_fparam"]
        self.dim_aparam = config["dim_aparam"]
        self.model_def_script = config.get("model_def_script")

    @lru_cache
    def get_model(self, suffix: str) -> str:
        """Save the fixture once per format and return its temporary path."""
        out_file = str(Path(tempdir.name) / f"{self.key}{suffix}")
        if suffix == ".dp":
            save_dp_model(out_file, load_dp_model(self.filename))
        elif suffix in (".pte", ".pt2"):
            export_yaml(self.filename, out_file)
        else:
            raise ValueError(f"Unsupported inference fixture format {suffix!r}")
        return out_file


@lru_cache
def get_cases() -> dict[str, Case]:
    """Get all test cases.

    Returns
    -------
    dict[str, Case]
        A dictionary containing all test cases.

    Examples
    --------
    To get a specific case:

    >>> get_cases()["se_e2_a"]
    """
    cases = {}
    for path in sorted(DEPLOYMENT_EXPECTED.glob("*-testcase.yaml")):
        case = Case(path)
        cases[case.key] = case
    return cases
