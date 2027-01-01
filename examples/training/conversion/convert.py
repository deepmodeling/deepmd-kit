# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert the labeled VASP frame to two DeePMD system formats."""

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
outputs = (("deepmd/npy", "water"), ("deepmd/hdf5", "water.hdf5#/H2O"))
with TemporaryDirectory(dir=destination.parent) as directory:
    stage = Path(directory)
    for fmt, name in outputs:
        path = str(stage / name)
        source.to(fmt, path)
        result = dpdata.LabeledSystem(path, fmt=fmt)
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
for _, name in outputs:
    print(
        destination / name, source.get_nframes(), "frame,", source.get_natoms(), "atoms"
    )
