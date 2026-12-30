# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check MPI ghost exchange for the DPA2 bounded graph archive."""

from __future__ import (
    annotations,
)

import importlib.util
import os
import shutil
from pathlib import (
    Path,
)

import numpy as np
import pytest
from lammps_test_utils import (
    run_mpi_pair_runner,
)
from write_lmp_data import (
    write_lmp_data,
)

# Reuses the same generic mpirun driver as the DPA3 multi-rank tests —
# the script is descriptor-agnostic (just LAMMPS + pair_style deepmd).
RUNNER_PATH = Path(__file__).parent / "run_mpi_pair_deepmd_dpa3_pt2.py"

pb_file = Path(__file__).parent.parent.parent / "tests" / "infer" / "deeppot_dpa2.pt2"
data_file = Path(__file__).parent / "data_dpa2_pt2.lmp"

box = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
coord = np.array(
    [
        [12.83, 2.56, 2.18],
        [12.09, 2.87, 2.74],
        [0.25, 3.32, 1.68],
        [3.36, 3.00, 1.81],
        [3.51, 2.51, 2.60],
        [4.27, 3.22, 1.56],
    ]
)
type_OH = np.array([1, 2, 2, 1, 2, 2])


def setup_module() -> None:
    write_lmp_data(box, coord, type_OH, data_file)


def teardown_module() -> None:
    if data_file.exists():
        os.remove(data_file)


@pytest.mark.skipif(
    shutil.which("mpirun") is None, reason="MPI is not installed on this system"
)
@pytest.mark.skipif(
    importlib.util.find_spec("mpi4py") is None, reason="mpi4py is not installed"
)
def test_pair_deepmd_mpi_dpa2() -> None:
    """RepFormer halo exchanges reproduce the single-rank graph calculation."""
    out_mpi, out_ref = [
        run_mpi_pair_runner(RUNNER_PATH, data_file, pb_file, nprocs=ranks, timeout=600)
        for ranks in (2, 1)
    ]
    assert out_mpi["pe"] == pytest.approx(out_ref["pe"], rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(out_mpi["forces"], out_ref["forces"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        out_mpi["virials"], out_ref["virials"], atol=1e-8, rtol=0
    )
