# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate virtual-spin pair styles before or after rotating a moment.

Single-rank evaluation uses owner indices. With multiple ranks the MPI
program exchanges features for physical and virtual atoms separately.
"""

from __future__ import (
    annotations,
)

import argparse

import numpy as np
from lammps import (
    lammps,
)
from mpi4py import (
    MPI,
)

from ..pair import (
    centroid_virials,
)


def _evaluate(lmp: lammps, args: argparse.Namespace) -> None:
    commands = lmp.cmd
    commands.processors(args.processors)
    commands.units("metal")
    commands.boundary("p p p")
    commands.atom_style("spin")
    if args.newton_off:
        commands.newton("off")
    if not args.no_atom_map:
        commands.atom_modify("map yes")
    commands.neighbor(f"{args.skin} bin")
    commands.neigh_modify("every 10 delay 0 check no")
    commands.read_data(args.DATAFILE)
    commands.mass("1 58")
    commands.mass("2 16")
    if args.mass3 is not None:
        # NULL-type fixture: third LAMMPS type maps to deepmd atype=-1
        # via pair_coeff and is filtered before model evaluation. Mass
        # is physically irrelevant.
        commands.mass(f"3 {args.mass3}")
    commands.timestep(0.0005)
    if not args.set_spin:
        commands.fix("1 all nve")

    # A uniform parameter also covers domains with zero owned atomic rows.
    commands.pair_style(f"deepspin {args.MODEL} aparam 1.0")
    commands.pair_coeff(args.pair_coeff)
    commands.compute("virial all centroid/stress/atom NULL pair")
    # The magnetic field is exposed through a per-atom compute.
    commands.compute("fmprop all property/atom fmx fmy fmz")
    commands.run(0)

    if args.set_spin:
        commands.set(args.set_spin)
        commands.run("1 pre no post no")
        assert lmp.extract_setting("neigh_ago") == 1

    # The instance communicator gathers ID-ordered atomic outputs before close.
    forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
    ids = np.array(lmp.gather_atoms("id", 0, 1))
    np.testing.assert_array_equal(ids, np.arange(1, lmp.get_natoms() + 1))
    virials = centroid_virials(lmp, "c_virial")
    magnetic = np.array(lmp.gather("c_fmprop", 1, 3)).reshape(-1, 3)
    energy = lmp.get_thermo("pe")
    if MPI.COMM_WORLD.rank == 0:
        np.savez(
            args.OUTPUT, pe=energy, forces=forces, force_mag=magnetic, virials=virials
        )


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("DATAFILE")
    parser.add_argument("MODEL")
    parser.add_argument("OUTPUT")
    parser.add_argument("--processors", required=True)
    parser.add_argument("--pair-coeff", default="* *")
    parser.add_argument("--mass3", type=float)
    parser.add_argument("--newton-off", action="store_true")
    parser.add_argument("--skin", type=float, default=2.0)
    parser.add_argument("--set-spin")
    parser.add_argument("--no-atom-map", action="store_true")
    args = parser.parse_args()
    assert np.prod([int(size) for size in args.processors.split()]) == comm.size

    with lammps(comm=comm, cmdargs=["-log", "none"]) as lmp:
        _evaluate(lmp, args)
    MPI.Finalize()


if __name__ == "__main__":
    main()
