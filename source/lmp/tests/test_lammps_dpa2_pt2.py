# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check MPI ghost exchange for the DPA2 dense neighbor-list archive."""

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
    if os.environ.get("ENABLE_PYTORCH", "1") != "1":
        pytest.skip(
            "Skip test because PyTorch support is not enabled.",
        )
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
    """Multi-rank DPA2 .pt2 dispatch must match the same-archive
    single-rank reference for energy, forces, and virial.

    Verifies that:
    - ``DeepPotPTExpt::compute`` correctly routes to the with-comm
      artifact for DPA2 (descriptor-agnostic dispatch).
    - The pt_expt ``DescrptBlockRepformers._exchange_ghosts`` override
      drives ``deepmd_export::border_op`` for repformer's per-layer
      ghost exchange (the path equivalent to DPA3's repflows).
    - Different ``model_nnei`` from DPA3 (DPA2 repformer has nsel=15
      vs DPA3's e_sel=30) — exercises the dynamic-nnei with-comm
      trace at a different baked-in value.

    No hardcoded reference; compares against a same-archive single-rank
    run (``mpirun -n 1`` + ``processors 1 1 1`` falls back to the
    regular artifact).
    """
    out_mpi, out_ref = [
        run_mpi_pair_runner(RUNNER_PATH, data_file, pb_file, nprocs=ranks, timeout=600)
        for ranks in (2, 1)
    ]
    assert out_mpi["pe"] == pytest.approx(out_ref["pe"], rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(out_mpi["forces"], out_ref["forces"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        out_mpi["virials"], out_ref["virials"], atol=1e-8, rtol=0
    )
