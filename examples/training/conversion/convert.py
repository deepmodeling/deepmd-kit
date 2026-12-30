# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert the labeled VASP frame to two DeePMD system formats."""

from pathlib import (
    Path,
)

import dpdata
import numpy as np

source = dpdata.LabeledSystem("datasets/vasp/OUTCAR", fmt="vasp/outcar")
Path("converted").mkdir()
for fmt, path in (
    ("deepmd/npy", "converted/water"),
    ("deepmd/hdf5", "converted/water.hdf5#/H2O"),
):
    source.to(fmt, path)
    result = dpdata.LabeledSystem(path, fmt=fmt)
    np.testing.assert_array_equal(result["atom_names"], source["atom_names"])
    for field in ("atom_types", "coords", "cells", "energies", "forces", "virials"):
        np.testing.assert_array_equal(result[field], source[field])
    print(path, result.get_nframes(), "frame,", result.get_natoms(), "atoms")
