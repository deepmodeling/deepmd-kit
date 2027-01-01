# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate graph pair styles across MPI domains with LAMMPS.

Request the regular, message-passing or compact canonical program through
the same pair style. Gather atomic forces in eV/angstrom and centroid
virials in eV in global atom ID order.
"""

from __future__ import (
    annotations,
)

import argparse
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
from mpi4py import (
    MPI,
)

from tests.integration.lammps.drivers.session import (
    LammpsRuntime,
    check_partition,
    snapshot,
)
from tests.integration.lammps.fixtures.pair import (
    atomic_lammps_commands,
    gather,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from lammps import (
        lammps,
    )

comm = MPI.COMM_WORLD


def check_null_exchange(lmp: lammps, nsteps: int) -> None:
    """Check the owner of each NULL atom on both sides of the second rebuild."""
    for step in range(nsteps + 1):
        if step:
            lmp.command("run 1 pre no post no")
            assert lmp.get_thermo("nbuild") == step
        # The two atoms trade owners without changing either rank's atom count.
        nlocal = lmp.extract_setting("nlocal")
        ids = lmp.numpy.extract_atom("id")[:nlocal]
        types = lmp.numpy.extract_atom("type")[:nlocal]
        owners = comm.allgather(ids[types == 3].tolist())
        expected = [[7], [8]] if step < 2 else [[8], [7]]
        assert owners == expected, (step, owners)


@contextmanager
def graph_instance(kokkos: bool) -> Iterator[lammps]:
    """Use up to one device per rank, including when ranks outnumber GPUs."""
    with LammpsRuntime(kokkos=kokkos, suffix=True) as runtime, runtime.open() as lmp:
        yield lmp


def _setup(lmp: lammps, args: argparse.Namespace) -> None:
    lmp.command(f"processors {args.processors}")
    masses = (16, 2) if args.mass3 is None else (16, 2, args.mass3)
    lmp.commands_list(
        atomic_lammps_commands(
            args.DATAFILE,
            boundary=args.boundary,
            atom_map=None if args.no_atom_map else "yes",
            masses=masses,
            neigh_every=args.neigh_every,
        )
    )
    if args.real_temp is not None:
        lmp.command("group realgroup type 1 2")
        lmp.command(
            f"velocity realgroup create {args.real_temp:.6f} 12345 mom yes rot yes"
        )
    # The Kokkos style is named explicitly, so that a plugin without it fails
    # instead of falling back to the host style.
    pair_style_line = f"{'deepmd/kk' if args.kokkos else 'deepmd'} {args.MODEL}"
    if args.pair_extra:
        pair_style_line += f" {args.pair_extra}"
    lmp.command(f"pair_style {pair_style_line}")
    lmp.command(f"pair_coeff {args.pair_coeff}")


def _tallies(lmp: lammps, atomic: bool) -> dict[str, np.ndarray]:
    result = snapshot(lmp, virial=atomic)
    result["atom_energy"] = gather(lmp, "c_eatom", 1).ravel()
    pressure = lmp.numpy.extract_compute("p", 0, 1)[:6]
    result["virial"] = pressure * lmp.get_thermo("vol") / lmp.extract_global("nktv2p")
    return result


def _long_range(lmp: lammps, args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Exercise PME mesh changes or an open partition emptying and refilling."""
    atomic = args.tallies == "atomic"
    if atomic:
        lmp.command("compute virial all centroid/stress/atom NULL pair")
    lmp.commands_list(
        [
            "unfix 1",
            "compute eatom all pe/atom pair",
            "compute total all reduce sum c_eatom",
            "compute p all pressure NULL pair",
            "thermo_style custom step pe c_total c_p[*]",
            "run 0",
        ]
    )
    check_partition(lmp, args.partition)
    initial = _tallies(lmp, atomic)
    if not args.check_reentry:
        return initial
    check_partition(lmp, "balanced")
    lmp.command("change_box all x delta 0 80 units box")
    lmp.command("displace_atoms all move 20 0 0 units box")
    lmp.command("run 0")
    expanded = _tallies(lmp, atomic)
    if args.boundary == "p p p":
        assert abs(expanded["pe"] - initial["pe"]) > 1e-3
    else:
        check_partition(lmp, "empty")
        for key in initial:
            np.testing.assert_allclose(expanded[key], initial[key], atol=1e-5, rtol=0)
    lmp.command("displace_atoms all move -20 0 0 units box")
    lmp.command("change_box all x delta 0 -80 units box")
    lmp.command("neigh_modify every 32 delay 0 check no")
    lmp.command("run 16")
    check_partition(lmp, "balanced")
    replay_force = np.array(lmp.gather_atoms("f", 1, 3))
    lmp.command("run 0")
    restored = _tallies(lmp, atomic)
    np.testing.assert_allclose(
        replay_force, restored["forces"].ravel(), atol=1e-5, rtol=0
    )
    for key in initial:
        np.testing.assert_allclose(restored[key], initial[key], atol=1e-5, rtol=0)
    return restored


def _halo_trajectory(lmp: lammps, nsteps: int) -> dict[str, np.ndarray]:
    assert lmp.extract_global("pair_style") == "deepmd/kk"
    assert lmp.extract_setting("kokkos_active") == 1
    counts = [comm.allgather(lmp.extract_setting("nlocal"))]
    assert min(counts[0]) > 0
    if comm.size > 1:
        assert min(comm.allgather(lmp.extract_setting("nghost"))) > 0
    ages = [lmp.extract_setting("neigh_ago")]
    frames = [snapshot(lmp)]
    for _ in range(nsteps):
        lmp.command("run 1 pre no post no")
        ages.append(lmp.extract_setting("neigh_ago"))
        counts.append(comm.allgather(lmp.extract_setting("nlocal")))
        frames.append(snapshot(lmp))
    assert ages == [0, 1, 0, 1], ages
    assert counts[0] == counts[1] and counts[2] == counts[3], counts
    if comm.size > 1:
        assert counts[0] != counts[2], counts
    return {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}


def _evaluate(lmp: lammps, args: argparse.Namespace) -> dict[str, np.ndarray]:
    if args.tallies:
        return _long_range(lmp, args)
    if args.check_null == "exchange":
        assert args.nsteps == 3 and args.neigh_every == 1
        # Each atom moves 0.75 Å per step and passes x = 6.5 Å between steps 1 and 2.
        lmp.command("set atom 7 vx 1500")
        lmp.command("set atom 8 vx -1500")

    lmp.command("compute virial all centroid/stress/atom NULL pair")
    lmp.command("run 0")

    if args.check_null == "exchange":
        check_null_exchange(lmp, args.nsteps)
    elif args.check_null == "isolated":
        nlocal = lmp.extract_setting("nlocal")
        nall = nlocal + lmp.extract_setting("nghost")
        ids = lmp.numpy.extract_atom("id")[:nall]
        presence = comm.allgather((7 in ids[:nlocal], 7 in ids[nlocal:]))
        assert presence == [(True, False), (False, False)], presence
    elif args.check_halo_cadence:
        assert args.kokkos and args.nsteps == 3 and args.neigh_every == 2
        return _halo_trajectory(lmp, args.nsteps)
    elif args.nsteps > 0:
        lmp.command(f"run {args.nsteps}")

    check_partition(lmp, args.partition)
    return snapshot(lmp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("DATAFILE", type=Path)
    parser.add_argument("MODEL")
    parser.add_argument("OUTPUT", type=Path)
    parser.add_argument("--partition", choices=["excluded", "ghosts", "empty"])
    parser.add_argument("--nsteps", type=int, default=0)
    parser.add_argument("--processors", default="2 1 1")
    parser.add_argument("--boundary", default="p p p")
    parser.add_argument("--pair-coeff", default="* *")
    parser.add_argument("--mass3", type=float)
    parser.add_argument("--neigh-every", type=int, default=10)
    parser.add_argument("--no-atom-map", action="store_true")
    parser.add_argument("--pair-extra", default="")
    parser.add_argument("--real-temp", type=float)
    parser.add_argument("--kokkos", action="store_true")
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--check-null", choices=["exchange", "isolated"])
    scenario.add_argument("--check-halo-cadence", action="store_true")
    scenario.add_argument("--tallies", choices=["atomic", "frame"])
    parser.add_argument("--check-reentry", action="store_true")
    args = parser.parse_args()
    assert np.prod([int(size) for size in args.processors.split()]) == comm.size
    with graph_instance(args.kokkos) as lmp:
        _setup(lmp, args)
        result = _evaluate(lmp, args)
    if comm.rank == 0:
        np.savez(args.OUTPUT, **result)
    MPI.Finalize()


if __name__ == "__main__":
    main()
