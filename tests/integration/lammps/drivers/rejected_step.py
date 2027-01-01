# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect the forces left by a rejected hybrid pair evaluation."""

import sys

import numpy as np
import pytest
from lammps import (
    lammps,
)
from mpi4py import (
    MPI,
)


def main() -> None:
    """Only rank one has a pair at the harmonic program's hard cutoff."""
    with lammps(comm=MPI.COMM_WORLD, cmdargs=["-log", "none"]) as lmp:
        lmp.commands_list(
            [
                "units metal",
                "processors 2 1 1",
                "newton off",
                "region box block 0 40 0 40 0 40",
                "create_box 1 box",
                "create_atoms 1 single 7 10 10",
                "create_atoms 1 single 8 10 10",
                "create_atoms 1 single 25 10 10",
                "create_atoms 1 single 31 10 10",
                "mass 1 16",
                f'pair_style hybrid/overlay lj/cut 4 deepmd "{sys.argv[1]}"',
                "pair_coeff * * lj/cut 1 1",
                "pair_coeff * * deepmd O",
            ]
        )
        with pytest.raises(Exception, match="rank 1: Invalid DeePMD output force"):
            lmp.command("run 0")
        # At separation sigma, the LJ force has magnitude 24 epsilon/sigma.
        # The accepted rank must retain that contribution without adding
        # the harmonic force. The other pair lies outside the LJ cutoff.
        expected = np.zeros((2, 3))
        if MPI.COMM_WORLD.rank == 0:
            expected[:, 0] = [-24.0, 24.0]
        forces = lmp.numpy.extract_atom("f")[: lmp.extract_setting("nlocal")]
        np.testing.assert_array_equal(forces, expected)


if __name__ == "__main__":
    main()
