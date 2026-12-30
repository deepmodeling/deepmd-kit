# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared MPI driver for DeepMD and DeepSpin LAMMPS pair-style tests."""

import argparse
from typing import (
    NamedTuple,
)

import numpy as np
from lammps import lammps as Lammps
from mpi4py import (
    MPI,
)


class PairStyleConfig(NamedTuple):
    """LAMMPS commands that differ between the DeepMD and DeepSpin runners."""

    atom_style: str
    masses: tuple[str, str]
    pair_style: str


def run_mpi_pair_deepmd(config: PairStyleConfig) -> None:
    """Run the common two-rank model-deviation scenario.

    The public runner scripts remain separate because their model and data-file
    contracts differ.  Keeping those scripts as wrappers also preserves their
    command-line entry points for pytest and external build tooling.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("DATAFILE", type=str)
    parser.add_argument("PBFILE", type=str)
    parser.add_argument("PBFILE2", type=str)
    parser.add_argument("MD_FILE", type=str)
    parser.add_argument("OUTPUT", type=str)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--nopbc", action="store_true")
    args = parser.parse_args()

    # The x split owns 4 and 2 atoms, while the y split leaves one rank empty.
    processors = "2 1 1" if args.balance else "1 2 1"
    boundary = "f f f" if args.nopbc else "p p p"
    # LAMMPS must release its communicator before MPI finalization.
    with Lammps(cmdargs=["-log", "none"]) as lmp:
        lmp.commands_list(
            [
                f"processors {processors}",
                "units metal",
                f"boundary {boundary}",
                f"atom_style {config.atom_style}",
                "neighbor 2.0 bin",
                "neigh_modify every 10 delay 0 check no",
                f"read_data {args.DATAFILE}",
                f"mass 1 {config.masses[0]}",
                f"mass 2 {config.masses[1]}",
                "timestep 0.0005",
                "fix 1 all nve",
                f"pair_style {config.pair_style} {args.PBFILE} {args.PBFILE2} "
                f"out_file {args.MD_FILE} out_freq 1 atomic relative 1.0",
                "pair_coeff * *",
                "run 0",
            ]
        )
        pe = lmp.get_thermo("pe")
        if MPI.COMM_WORLD.Get_rank() == 0:
            np.savetxt(args.OUTPUT, np.array([pe]))
    MPI.Finalize()
