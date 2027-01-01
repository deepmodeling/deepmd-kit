# SPDX-License-Identifier: LGPL-3.0-or-later
"""Open long-range evaluation without a request for atomic virials."""

import sys
from pathlib import (
    Path,
)

import numpy as np
from mpi4py import (
    MPI,
)

from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_ORDER,
    Lammps,
    atomic_lammps_commands,
    check_water_outputs,
    run_pressure,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)


def main() -> None:
    data, model = map(Path, sys.argv[1:])
    reference = read_expected_ref(model.with_suffix(".expected"))["default"]
    comm = MPI.COMM_WORLD
    with Lammps(comm=comm, cmdargs=["-log", "none"]) as lmp:
        lmp.command(f"processors {comm.size} 1 1")
        lmp.commands_list(
            atomic_lammps_commands(data, boundary="f f f", atom_map="yes")
        )
        lmp.command(f"pair_style deepmd {model}")
        lmp.command("pair_coeff * *")
        lmp.command("thermo_style custom step pe pxx pyy pzz pxy pxz pyz")
        pressure = run_pressure(lmp)
        counts = comm.allgather(lmp.extract_setting("nlocal"))
        assert counts == ([6] if comm.size == 1 else [4, 2])
        check_water_outputs(lmp, reference, "metal", centroid=False)
        # Zero velocities leave only the pair contribution to pressure.
        virial = reference["expected_v"].reshape(-1, 9).sum(axis=0)
        np.testing.assert_allclose(
            pressure * lmp.get_thermo("vol") / constants.nktv2p,
            virial[list(CENTROID_ORDER[:6])],
            rtol=1e-8,
            atol=1e-10,
        )


if __name__ == "__main__":
    main()
