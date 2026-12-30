# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate graph pair styles across MPI domains with LAMMPS.

Request the regular, message-passing or compact canonical program through
the same pair style. Atom arrays are gathered in global ID order. The
centroid stress has units of pressure times volume and opposite sign to
the DeepPot virial.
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


def check_domain_rows(lmp: lammps, model: str, reusable: bool) -> None:
    """Check the force return and the associated node extent on this rank."""
    from pathlib import (
        Path,
    )

    import torch

    from .. import (
        constants,
    )
    from ..models import (
        read_expected_ref,
    )

    ref = read_expected_ref(Path(model).with_suffix(".expected"))["default_state"]
    lmp.command("unfix 1")  # Keep the reference coordinates through the rebuild.
    lmp.command("compute p all pressure NULL pair")
    lmp.command("thermo_style custom step pe c_p[1] c_p[2] c_p[3] c_p[4] c_p[5] c_p[6]")
    lmp.command("thermo 1")
    for step, command in enumerate(("run 0", "run 1 pre no post no")):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
        ) as prof:
            lmp.command(command)
        assert lmp.extract_setting("neigh_ago") == (step if reusable else 0)
        if step == 1:
            assert lmp.get_thermo("nbuild") == int(not reusable)
        nodes = lmp.extract_setting("nlocal") + lmp.extract_setting("nghost")
        padded = (nodes + 255) // 256 * 256
        assert padded > nodes and lmp.extract_setting("nghost") > 0
        expected = nodes if reusable else padded
        if step == 0:
            folded = any(e.name == "deepmd::border_accumulate_" for e in prof.events())
            assert folded == reusable
        # The atype tensor has one entry for each model row supplied by deepmd/kk.
        rows = [
            event.input_shapes[7][0]
            for event in prof.events()
            if event.name == "deepmd::dpa4c_canonical_compress_energy_force"
        ]
        assert rows == [expected], (rows, expected, nodes)
        np.testing.assert_allclose(
            lmp.get_thermo("pe"), ref["expected_e"].sum(), rtol=1e-5, atol=1e-5
        )
        forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(
            forces, ref["expected_f"].reshape(-1, 3), rtol=1e-4, atol=1e-5
        )
        virial = (
            lmp.numpy.extract_compute("p", 0, 1)[:6]
            * lmp.get_thermo("vol")
            / constants.nktv2p
        )
        np.testing.assert_allclose(
            virial, ref["expected_tot_v"][[0, 4, 8, 1, 2, 5]], rtol=1e-4, atol=1e-5
        )


def check_ghost_regrowth(lmp: lammps, shift: float) -> None:
    """Compare an interacting pair before and after one ghost leaves and returns."""

    # Each rank owns one atom. Reinitialize with no ghost on the left rank,
    # then restore the pair during a rebuild without another initialization.
    def counts() -> list[tuple[int, int]]:
        return comm.allgather(
            (lmp.extract_setting("nlocal"), lmp.extract_setting("nghost"))
        )

    lmp.command("run 0")
    assert counts() == [(1, 1), (1, 1)]
    coord = np.array(lmp.gather_atoms("x", 1, 3))
    force = np.array(lmp.gather_atoms("f", 1, 3))
    energy = lmp.get_thermo("pe")
    assert np.max(np.abs(force)) > 1e-5
    lmp.command("group right type 2")
    lmp.command(f"displace_atoms right move {shift} 0 0 units box")
    lmp.command(f"velocity right set {-shift / lmp.get_thermo('dt')} 0 0 units box")
    lmp.command("run 0")
    assert counts() == [(1, 0), (1, 1)]
    lmp.command("run 1 pre no post no")
    assert counts() == [(1, 1), (1, 1)]
    np.testing.assert_allclose(lmp.gather_atoms("x", 1, 3), coord, rtol=0, atol=1e-12)
    np.testing.assert_allclose(lmp.gather_atoms("f", 1, 3), force, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(lmp.get_thermo("pe"), energy, rtol=1e-5, atol=1e-5)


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


def _setup(lmp: lammps, args: argparse.Namespace) -> None:
    # Fix the domain decomposition; one rank provides the complete-system reference.
    lmp.command(f"processors {args.processors}")
    lmp.command("units metal")
    lmp.command(f"boundary {args.boundary}")
    lmp.command("atom_style atomic")
    # On one rank a message-passing model reads features by owner index.
    # With multiple ranks the halo exchange supplies those features instead.
    if not args.no_atom_map:
        lmp.command("atom_modify map yes")
    lmp.command("neighbor 2.0 bin")
    lmp.command(f"neigh_modify every {args.neigh_every} delay 0 check no")
    lmp.command(f"read_data {args.DATAFILE}")
    lmp.command("mass 1 16")
    lmp.command("mass 2 2")
    if args.mass3 is not None:
        # Used by the NULL-type test where the data file has a 3rd LAMMPS
        # type that maps to a NULL deepmd atype (filtered before model
        # evaluation). The mass value is physically irrelevant — these
        # atoms get zero force from the deepmd model.
        lmp.command(f"mass 3 {args.mass3}")
    lmp.command("timestep 0.0005")
    lmp.command("fix 1 all nve")
    if args.real_temp is not None:
        lmp.command("group realgroup type 1 2")
        lmp.command(
            f"velocity realgroup create {args.real_temp:.6f} 12345 mom yes rot yes"
        )
    if args.check_null == "exchange":
        assert args.nsteps == 3 and args.neigh_every == 1
        # Each atom moves 0.75 Å per step and passes x = 6.5 Å between steps 1 and 2.
        lmp.command("set atom 7 vx 1500")
        lmp.command("set atom 8 vx -1500")

    # The Kokkos style is named explicitly, so that a plugin without it fails
    # instead of falling back to the host style.
    pair_style_line = f"{'deepmd/kk' if args.kokkos else 'deepmd'} {args.MODEL}"
    if args.pair_extra:
        pair_style_line += f" {args.pair_extra}"
    lmp.command(f"pair_style {pair_style_line}")
    lmp.command(f"pair_coeff {args.pair_coeff}")


def _evaluate(lmp: lammps, args: argparse.Namespace) -> None:
    if args.check_mesh_reentry:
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
        replay_force = np.array(lmp.gather_atoms("f", 1, 3))

    # Per-atom virial from the pair contribution. ``centroid/stress/atom``
    # is parallel-safe (rank-local data, gathered below). LAMMPS computes
    # stress*volume per atom in internal units; the parent test reverses
    # the unit conversion (divide by ``constants.nktv2p``) before comparing
    # against the reference virial.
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
        assert lmp.extract_global("pair_style") == "deepmd/kk"
        assert lmp.extract_setting("kokkos_active") == 1
        counts = [comm.allgather(lmp.extract_setting("nlocal"))]
        assert min(counts[0]) > 0
        if comm.size > 1:
            assert min(comm.allgather(lmp.extract_setting("nghost"))) > 0
        ages = [lmp.extract_setting("neigh_ago")]
        for _ in range(args.nsteps):
            lmp.command("run 1 pre no post no")
            ages.append(lmp.extract_setting("neigh_ago"))
            counts.append(comm.allgather(lmp.extract_setting("nlocal")))
        assert ages == [0, 1, 0, 1], ages
        assert counts[0] == counts[1] and counts[2] == counts[3], counts
        if comm.size > 1:
            assert counts[0] != counts[2], counts
    elif args.nsteps > 0:
        lmp.command(f"run {args.nsteps}")

    # LAMMPS gathers on the instance communicator and sorts by consecutive atom ID.
    forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
    if args.check_mesh_reentry:
        np.testing.assert_allclose(replay_force, forces.ravel(), atol=1e-5, rtol=0)
    ids = np.array(lmp.gather_atoms("id", 0, 1))
    np.testing.assert_array_equal(ids, np.arange(1, lmp.get_natoms() + 1))
    virials = np.array(lmp.gather("c_virial", 1, 9)).reshape(-1, 9)
    energy = lmp.get_thermo("pe")
    if comm.rank == 0:
        np.savez(args.OUTPUT, pe=energy, forces=forces, virials=virials)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("DATAFILE")
    parser.add_argument("MODEL")
    parser.add_argument("OUTPUT", nargs="?")
    parser.add_argument("--nsteps", type=int, default=0)
    parser.add_argument("--processors", default="2 1 1")
    parser.add_argument("--boundary", default="p p p")
    parser.add_argument("--pair-coeff", default="* *")
    parser.add_argument("--mass3", type=float)
    parser.add_argument("--neigh-every", type=int, default=10)
    parser.add_argument("--no-atom-map", action="store_true")
    parser.add_argument("--check-null", choices=["exchange", "isolated"])
    parser.add_argument("--pair-extra", default="")
    parser.add_argument("--real-temp", type=float)
    parser.add_argument("--kokkos", action="store_true")
    parser.add_argument("--check-halo-cadence", action="store_true")
    parser.add_argument("--check-domain-rows", action="store_true")
    parser.add_argument("--check-ghost-regrowth", type=float, metavar="SHIFT")
    parser.add_argument("--check-mesh-reentry", action="store_true")
    args = parser.parse_args()
    assert np.prod([int(size) for size in args.processors.split()]) == comm.size
    if args.check_halo_cadence:
        assert args.kokkos and args.nsteps == 3 and args.neigh_every == 2

    cmdargs = ["-log", "none"]
    if args.kokkos:
        import torch

        devices = min(comm.Get_size(), torch.cuda.device_count())
        cmdargs += ["-k", "on", "g", str(devices), "-sf", "kk", "-pk", "kokkos"]
        cmdargs += ["neigh", "full", "newton", "off"]
        cmdargs += ["comm", "host", "gpu/aware", "off"]
    lmp = lammps(cmdargs=cmdargs)
    try:
        if args.kokkos:
            assert devices > 0 and lmp.extract_setting("kokkos_active") == 1
            assert lmp.extract_setting("kokkos_ngpus") == devices
        _setup(lmp, args)
        if args.check_domain_rows:
            check_domain_rows(lmp, args.MODEL, args.neigh_every > 1)
        elif args.check_ghost_regrowth is not None:
            check_ghost_regrowth(lmp, args.check_ghost_regrowth)
        else:
            _evaluate(lmp, args)
    finally:
        # Release the model and Kokkos runtime before finalizing their communicator.
        library = lmp.lib
        lmp.close()
        if args.kokkos:
            library.lammps_kokkos_finalize()
    MPI.Finalize()


if __name__ == "__main__":
    main()
