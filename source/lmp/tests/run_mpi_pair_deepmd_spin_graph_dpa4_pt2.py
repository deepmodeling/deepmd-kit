# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-rank LAMMPS driver for the native-spin DPA4 graph ``.pt2`` fixture.

``atom_style spin`` runner of ``pair_style deepspin`` or ``dpa4spin`` for
the multi-rank comparisons of the native-spin DPA4 graph archives.  Their
graph lower carries the halo exchange of the further message-passing blocks
in its main program, so ``NativeSpinPTExpt`` drives a real domain-decomposed
run for both styles (per-block ghost FEATURE refresh through the border plan;
ghost SPINS arrive through the LAMMPS ``sp`` forward-comm).

Rank 0 writes potential energy + per-atom force (3 cols) + per-atom
force_mag (3 cols) to ``OUTPUT``, id-ordered, so the parent pytest process
can compare a 2-rank run against a 1-rank run on the SAME archive.  Same
output convention as ``run_mpi_pair_deepmd_spin_dpa3_pt2.py`` minus the
virial columns (the native-spin fixture takes no fparam/aparam).
"""

from __future__ import (
    annotations,
)

import argparse
from pathlib import (
    Path,
)

import numpy as np
from dpa4_spin_harness import (
    spin_commands,
)
from lammps import lammps as Lammps
from mpi4py import (
    MPI,
)

rank = MPI.COMM_WORLD.Get_rank()

parser = argparse.ArgumentParser()
parser.add_argument(
    "DATAFILE", type=str, help="LAMMPS data file (atom positions + spin)"
)
parser.add_argument("PB_FILE", type=str, help=".pt2 model file (native-spin graph)")
parser.add_argument(
    "OUTPUT", type=str, help="Output for energy, force and magnetic force"
)
parser.add_argument(
    "--processors",
    type=str,
    default="2 1 1",
    help="LAMMPS processors grid. Default '2 1 1' forces multi-rank "
    "domain decomposition (nswap>0). Pass '1 1 1' for a single-rank "
    "reference run on the same archive.",
)
parser.add_argument(
    "--pair-style",
    choices=("deepspin", "dpa4spin"),
    default="deepspin",
    help="Pair style that serves the archive; both store the precession "
    "magnetic force by default.",
)
args = parser.parse_args()

with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
    lmp.command(f"processors {args.processors}")
    lmp.commands_list(
        spin_commands(Path(args.DATAFILE), Path(args.PB_FILE), args.pair_style)
    )
    lmp.command("run 0")
    forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
    magnetic = np.array(lmp.gather("c_fmprop", 1, 3)).reshape(-1, 3)
    energy = lmp.get_thermo("pe")
    if rank == 0:
        with open(args.OUTPUT, "w") as output:
            output.write(f"{energy:.16e}\n")
            np.savetxt(output, np.column_stack((forces, magnetic)), fmt="%.16e")

MPI.Finalize()
