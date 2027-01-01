# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run two independent DeepMD LAMMPS instances on MPI subcommunicators."""

import argparse
from pathlib import (
    Path,
)

import numpy as np
from lammps import (
    lammps,
)
from mpi4py import (
    MPI,
)

from tests.integration.lammps.fixtures.pair import (
    atomic_lammps_commands,
)


def main() -> None:
    """Load a different model in each two-rank LAMMPS communicator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("data_file", type=Path)
    parser.add_argument("model_a")
    parser.add_argument("model_b")
    parser.add_argument("output_a")
    parser.add_argument("output_b")
    args = parser.parse_args()

    parent = MPI.COMM_WORLD
    if parent.Get_size() != 4:
        raise RuntimeError("This regression runner requires exactly four ranks")

    color = parent.Get_rank() // 2
    comm = parent.Split(color, parent.Get_rank())
    model = args.model_a if color == 0 else args.model_b
    output = args.output_a if color == 0 else args.output_b

    try:
        with lammps(comm=comm, cmdargs=["-log", "none"]) as lmp:
            lmp.commands_list(
                [
                    "processors 1 2 1",
                    *atomic_lammps_commands(args.data_file),
                    f"pair_style deepmd {model}",
                    "pair_coeff * *",
                    "run 0",
                ]
            )
            # Every rank participates in this ID-ordered collective.
            forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
            if comm.Get_rank() == 0:
                np.savetxt(output, forces)
    finally:
        comm.Free()
    parent.Barrier()
    MPI.Finalize()


if __name__ == "__main__":
    main()
