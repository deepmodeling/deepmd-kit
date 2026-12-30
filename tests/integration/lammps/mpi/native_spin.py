# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin system setup and MPI evaluation of both spin pair styles."""

from __future__ import (
    annotations,
)

import argparse
from pathlib import (
    Path,
)

import numpy as np
from lammps import lammps as Lammps

from ..spin import (
    spin_commands,
)


def main() -> None:
    from mpi4py import (
        MPI,
    )

    rank = MPI.COMM_WORLD.Get_rank()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("DATAFILE", type=Path)
    parser.add_argument("MODEL", type=Path)
    parser.add_argument("OUTPUT", type=Path)
    parser.add_argument("--processors", required=True)
    parser.add_argument("--pair-style", choices=("deepspin", "dpa4spin"), required=True)
    args = parser.parse_args()
    assert (
        np.prod([int(size) for size in args.processors.split()]) == MPI.COMM_WORLD.size
    )

    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.command(f"processors {args.processors}")
        lmp.commands_list(spin_commands(args.DATAFILE, args.MODEL, args.pair_style))
        lmp.command("run 0")
        forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        magnetic = np.array(lmp.gather("c_fmprop", 1, 3)).reshape(-1, 3)
        energy = lmp.get_thermo("pe")
        if rank == 0:
            np.savez(args.OUTPUT, pe=energy, forces=forces, force_mag=magnetic)

    MPI.Finalize()


if __name__ == "__main__":
    main()
