# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert a labeled VASP frame to DeePMD NPY and verify the saved arrays."""

from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)

import dpdata
import numpy as np

destination = Path("converted")
if destination.exists(follow_symlinks=False):
    raise FileExistsError(f"Choose a fresh example directory. Found {destination}.")

source = dpdata.LabeledSystem("datasets/vasp/OUTCAR", fmt="vasp/outcar")
with TemporaryDirectory(dir=destination.parent) as directory:
    stage = Path(directory)
    path = str(stage / "water")
    source.to("deepmd/npy", path, comp_prec=np.float64)
    result = dpdata.LabeledSystem(path, fmt="deepmd/npy")
    for field in (
        "atom_names",
        "atom_types",
        "coords",
        "cells",
        "energies",
        "forces",
        "virials",
    ):
        np.testing.assert_array_equal(result[field], source[field])
    stage.rename(destination)
print(
    destination / "water", source.get_nframes(), "frame,", source.get_natoms(), "atoms"
)
