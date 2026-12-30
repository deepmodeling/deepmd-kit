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

from ..pair import (
    atomic_lammps_commands,
    centroid_virials,
)
from .session import (
    LammpsRuntime,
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
    devices = None
    if kokkos:
        import torch

        devices = min(comm.size, torch.cuda.device_count())
    with LammpsRuntime(devices, suffix=True) as runtime, runtime.open() as lmp:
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


def _mesh_reentry(lmp: lammps) -> np.ndarray:
    # A rank without nodes can miss a mesh change. When it rejoins,
    # every rank must still enter the same collective replay vote.
    lmp.command("unfix 1")
    lmp.command("change_box all x delta 0 80 units box")
    lmp.command("displace_atoms all move 20 0 0 units box")
    lmp.command("run 0")
    nodes = lmp.extract_setting("nlocal") + lmp.extract_setting("nghost")
    sizes = comm.allgather(nodes)
    assert min(sizes) == 0
    lmp.command("displace_atoms all move -20 0 0 units box")
    lmp.command("change_box all x delta 0 -80 units box")
    lmp.command("neigh_modify every 32 delay 0 check no")
    lmp.command("run 16")
    assert min(comm.allgather(lmp.extract_setting("nlocal"))) > 0
    return np.array(lmp.gather_atoms("f", 1, 3))


def _snapshot(lmp: lammps) -> dict[str, np.ndarray]:
    """Collect results before a subsequent step can replace the atom layout."""
    ids = np.array(lmp.gather_atoms("id", 0, 1))
    np.testing.assert_array_equal(ids, np.arange(1, lmp.get_natoms() + 1))
    return {
        "pe": np.asarray(lmp.get_thermo("pe")),
        "forces": np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3),
        "virials": centroid_virials(lmp, "c_virial"),
    }


def _halo_trajectory(lmp: lammps, nsteps: int) -> dict[str, np.ndarray]:
    assert lmp.extract_global("pair_style") == "deepmd/kk"
    assert lmp.extract_setting("kokkos_active") == 1
    counts = [comm.allgather(lmp.extract_setting("nlocal"))]
    assert min(counts[0]) > 0
    if comm.size > 1:
        assert min(comm.allgather(lmp.extract_setting("nghost"))) > 0
    ages = [lmp.extract_setting("neigh_ago")]
    frames = [_snapshot(lmp)]
    for _ in range(nsteps):
        lmp.command("run 1 pre no post no")
        ages.append(lmp.extract_setting("neigh_ago"))
        counts.append(comm.allgather(lmp.extract_setting("nlocal")))
        frames.append(_snapshot(lmp))
    assert ages == [0, 1, 0, 1], ages
    assert counts[0] == counts[1] and counts[2] == counts[3], counts
    if comm.size > 1:
        assert counts[0] != counts[2], counts
    return {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}


def _evaluate(lmp: lammps, args: argparse.Namespace) -> dict[str, np.ndarray]:
    if args.check_null == "exchange":
        assert args.nsteps == 3 and args.neigh_every == 1
        # Each atom moves 0.75 Å per step and passes x = 6.5 Å between steps 1 and 2.
        lmp.command("set atom 7 vx 1500")
        lmp.command("set atom 8 vx -1500")

    replay_force = _mesh_reentry(lmp) if args.check_mesh_reentry else None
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

    result = _snapshot(lmp)
    if replay_force is not None:
        np.testing.assert_allclose(
            replay_force, result["forces"].ravel(), atol=1e-5, rtol=0
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("DATAFILE", type=Path)
    parser.add_argument("MODEL")
    parser.add_argument("OUTPUT", type=Path)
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
    scenario.add_argument("--check-mesh-reentry", action="store_true")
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
