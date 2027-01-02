# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared MPI driver for DeepMD and DeepSpin LAMMPS pair-style tests."""

import argparse

import numpy as np
from lammps import lammps as Lammps
from mpi4py import (
    MPI,
)

from tests.integration.lammps.drivers.session import (
    check_partition,
    snapshot,
)


def main() -> None:
    """Evaluate two models with either real owners or an empty domain."""
    parser = argparse.ArgumentParser()
    parser.add_argument("DATAFILE", type=str)
    parser.add_argument("MODEL", type=str)
    parser.add_argument("MODEL2", type=str)
    parser.add_argument("MD_FILE", type=str)
    parser.add_argument("OUTPUT", type=str)
    parser.add_argument(
        "--partition", choices=["balanced", "unowned", "ghosts", "empty"], required=True
    )
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--spin", action="store_true")
    args = parser.parse_args()
    pair_style = "deepspin" if args.spin else "deepmd"
    atom_style = "spin" if args.spin else "atomic"
    masses = (58, 16) if args.spin else (16, 2)

    # The y split leaves a rank without owned atoms.
    assert MPI.COMM_WORLD.size == 2
    processors = "2 1 1" if args.partition == "balanced" else "1 2 1"
    # LAMMPS must release its communicator before MPI finalization.
    with Lammps(cmdargs=["-log", "none"]) as lmp:
        lmp.commands_list(
            [
                f"processors {processors}",
                "units metal",
                f"boundary {args.boundary}",
                f"atom_style {atom_style}",
                "neighbor 2.0 bin",
                "neigh_modify every 10 delay 0 check no",
                f"read_data {args.DATAFILE}",
                f"mass 1 {masses[0]}",
                f"mass 2 {masses[1]}",
                "timestep 0.0005",
                "fix 1 all nve",
                f"pair_style {pair_style} {args.MODEL} {args.MODEL2} "
                f"out_file {args.MD_FILE} out_freq 1 atomic relative 1.0"
                + (" relative_mag 1.0" if args.spin else ""),
                "pair_coeff * *",
            ]
        )
        if args.spin:
            lmp.command("compute fmprop all property/atom fmx fmy fmz")
        lmp.command("run 0")
        check_partition(lmp, args.partition)
        fields = snapshot(lmp, spin=args.spin, virial=False)
        if MPI.COMM_WORLD.rank == 0:
            np.savez(args.OUTPUT, **fields)
    MPI.Finalize()


if __name__ == "__main__":
    main()
