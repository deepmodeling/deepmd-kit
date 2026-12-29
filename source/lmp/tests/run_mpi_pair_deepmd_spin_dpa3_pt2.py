# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-rank LAMMPS driver for the DPA3 spin GNN .pt2 fixture.

The DPA3 spin model with ``use_loc_mapping=False`` exchanges ghost features
through the with-comm program on multiple ranks. The single-rank calculation
uses local owner indices.

Rank 0 writes potential energy + per-atom forces (3 cols) +
per-atom force_mag (3 cols) + per-atom virial (9 cols, from
``compute centroid/stress/atom NULL pair`` in LAMMPS internal units)
to ``OUTPUT`` so the parent pytest process can compare against the
single-rank reference.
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

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

parser = argparse.ArgumentParser()
parser.add_argument(
    "DATAFILE", type=str, help="LAMMPS data file (atom positions + spin)"
)
parser.add_argument("PB_FILE", type=str, help=".pt2 model file (spin GNN)")
parser.add_argument(
    "OUTPUT", type=str, help="Output file for energies + forces + force_mag + virial"
)
parser.add_argument(
    "--nsteps",
    type=int,
    default=0,
    help="Number of MD steps to run after the initial force evaluation. "
    "Note: integrating spin requires fix nve/spin which is outside the "
    "scope of this multi-rank correctness test; we only run static "
    "force/energy evaluations and an optional run > 0 to exercise the "
    "with-comm dispatch across neighbour-list rebuilds.",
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
    "--pair-coeff",
    type=str,
    default="* *",
    help="pair_coeff arguments (after 'pair_coeff'). Default '* *' "
    "uses identity LAMMPS-type-to-deepmd-atype mapping. For NULL-type "
    "tests pass e.g. '* * Ni O NULL' so the third LAMMPS type becomes "
    "deepmd atype=-1 (filtered before model evaluation).",
)
parser.add_argument(
    "--mass3",
    type=float,
    default=None,
    help="Optional mass for LAMMPS atom type 3 (and any higher types). "
    "Used by the NULL-type fixture; ignored when only 2 types exist.",
)
parser.add_argument("--newton-off", action="store_true")
parser.add_argument("--skin", type=float, default=2.0)
parser.add_argument(
    "--set-spin", help="Arguments to set a spin while reusing the neighbor list."
)
parser.add_argument(
    "--no-atom-map",
    action="store_true",
    help="Omit ``atom_modify map yes`` from the LAMMPS input.  Used by "
    "the spin no-atom-map fail-fast / with-comm-fallback tests; LAMMPS "
    "rejects ``atom_modify map no`` so omitting the command is the only "
    "way to leave the map disabled.",
)
args = parser.parse_args()

lmp = lammps(comm=comm)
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
commands.pair_style(f"deepspin {args.PB_FILE} aparam 1.0")
commands.pair_coeff(args.pair_coeff)
commands.compute("virial all centroid/stress/atom NULL pair")
# The magnetic field is exposed through a per-atom compute.
commands.compute("fmprop all property/atom fmx fmy fmz")
commands.run(0)

if args.set_spin:
    commands.set(args.set_spin)
    commands.run("1 pre no post no")
    assert lmp.extract_setting("neigh_ago") == 1
elif args.nsteps > 0:
    commands.run(args.nsteps)

# All per-atom data goes through the LAMMPS global gather API.
# ``c_fmprop`` is the compute defined above (fmx/fmy/fmz columns).
forces_global = lmp.gather_atoms("f", 1, 3)
ids_global = lmp.gather_atoms("id", 0, 1)
virial_global = lmp.gather("c_virial", 1, 9)
fm_global = lmp.gather("c_fmprop", 1, 3)

pe_global = lmp.get_thermo("pe")
natoms = lmp.get_natoms()
lmp.close()
if rank == 0:
    forces = np.array(forces_global, dtype=np.float64).reshape(natoms, 3)
    fm = np.array(fm_global, dtype=np.float64).reshape(natoms, 3)
    virials = np.array(virial_global, dtype=np.float64).reshape(natoms, 9)
    ids = np.array(ids_global, dtype=np.int64).reshape(natoms)
    order = np.argsort(ids)
    forces = forces[order]
    fm = fm[order]
    virials = virials[order]
    with open(args.OUTPUT, "w") as f:
        f.write(f"{pe_global:.16e}\n")
        # Each row: 3 force + 3 force_mag + 9 virial = 15 columns.
        for fi, fmi, vi in zip(forces, fm, virials, strict=True):
            row = np.concatenate([fi, fmi, vi])
            f.write(" ".join(f"{v:.16e}" for v in row) + "\n")
