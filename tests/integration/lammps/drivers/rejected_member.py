# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check host forces after a secondary ensemble member fails on one rank."""

import sys

import numpy as np
import pytest
from mpi4py import (
    MPI,
)

from tests.integration.lammps.fixtures.pair import (
    Lammps,
)


def main() -> None:
    driver, secondary, report, diagnostic = sys.argv[1:]
    comm = MPI.COMM_WORLD
    # The driver excludes the coincident O pair. Each O interacts with H
    # at one sigma, so the preceding LJ style contributes exactly 24 eV/Å.
    expected = np.zeros((3 if comm.rank == 0 else 0, 3))
    if comm.rank == 0:
        expected[:, 0] = [-24, -24, 48]
    for ensemble in (False, True):
        members = f'"{driver}"'
        if ensemble:
            members += f' "{secondary}" out_freq 1 atomic out_file "{report}"'
        with Lammps(comm=comm, cmdargs=["-log", "none"]) as lmp:
            lmp.commands_list(
                [
                    "units metal",
                    "boundary f f f",
                    "processors 2 1 1",
                    "region box block 0 50 0 50 0 50",
                    "create_box 2 box",
                    "create_atoms 1 single 5 5 5",
                    "create_atoms 1 single 5 5 5",
                    "create_atoms 2 single 6 5 5",
                    "mass * 16",
                    f"pair_style hybrid/overlay lj/cut 3 deepmd {members}",
                    "pair_coeff 1 2 lj/cut 1 1",
                    "pair_coeff * * deepmd O H",
                ]
            )
            if ensemble:
                with pytest.raises(Exception, match=diagnostic):
                    lmp.command("run 0")
            else:
                lmp.command("run 0")
            count = lmp.extract_setting("nlocal")
            ids = lmp.numpy.extract_atom("id")[:count]
            forces = lmp.numpy.extract_atom("f")[:count][np.argsort(ids)]
            if ensemble:
                np.testing.assert_array_equal(forces, expected)
            elif comm.rank == 0:
                assert np.linalg.norm(forces - expected) > 1e-4


if __name__ == "__main__":
    main()
