# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-rank LAMMPS driver for exported DeePMD energy models.

Run via ``mpirun -n N python run_mpi_pair_deepmd_dpa3_pt2.py DATAFILE PB_FILE OUTPUT``.
The C++ backend selects the model's regular, with-comm or compact canonical
entry point and exchanges intermediate features when the model requires it.

Rank 0 writes potential energy + per-atom forces (3 cols) + per-atom
virial (9 cols, from ``compute centroid/stress/atom NULL pair`` in
LAMMPS internal units) to ``OUTPUT`` so the parent pytest process can
compare against the single-rank reference.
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


def check_domain_rows(lmp: lammps, model: str, reusable: bool) -> None:
    """Check the force return and the associated node extent on this rank."""
    from pathlib import (
        Path,
    )

    import constants
    import torch
    from expected_ref import (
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


comm = MPI.COMM_WORLD
rank = comm.Get_rank()

parser = argparse.ArgumentParser()
parser.add_argument("DATAFILE", type=str, help="LAMMPS data file (atom positions)")
parser.add_argument("PB_FILE", type=str, help=".pt2 model file")
parser.add_argument("OUTPUT", type=str, help="Output file for energies + forces")
parser.add_argument(
    "--nsteps",
    type=int,
    default=0,
    help="Number of MD steps to run after the initial force evaluation; "
    "with --nsteps > 10 (LAMMPS neigh_modify every=10) the dispatch path "
    "is exercised across at least one neighbor-list rebuild.",
)
parser.add_argument(
    "--processors",
    type=str,
    default="2 1 1",
    help="LAMMPS processors grid. Default '2 1 1' forces multi-rank "
    "domain decomposition (nswap>0). Pass '1 1 1' for a single-rank "
    "reference run on the same archive (single-artifact dispatch).",
)
parser.add_argument(
    "--boundary",
    type=str,
    default="p p p",
    help="LAMMPS boundary style. Default 'p p p'; a model with a long-range "
    "module takes 'f f f', or 'p p p' when its module serves periodic systems.",
)
parser.add_argument(
    "--pair-coeff",
    type=str,
    default="* *",
    help="pair_coeff arguments (after 'pair_coeff'). Default '* *' "
    "uses identity LAMMPS-type-to-deepmd-atype mapping (assumes the "
    "data file's types match the model's type_map order). For NULL-type "
    "tests pass e.g. '* * O H NULL' so the third LAMMPS type becomes "
    "deepmd atype=-1 (filtered before model evaluation).",
)
parser.add_argument(
    "--mass3",
    type=float,
    default=None,
    help="Optional mass for LAMMPS atom type 3 (and any higher types). "
    "Used by the NULL-type fixture; ignored when only 2 types exist.",
)
parser.add_argument(
    "--neigh-every",
    type=int,
    default=10,
    help="LAMMPS ``neigh_modify every`` value. Default 10 mirrors the "
    "production-realistic interval. Pass 1 for tests that want to "
    "trigger nlist rebuilds on every step (and run a small ``--nsteps`` "
    "to keep wall time low while still exercising the rebuild path).",
)
parser.add_argument(
    "--no-atom-map",
    action="store_true",
    help="When set, omit ``atom_modify map yes`` from the LAMMPS input. "
    "Used by the no-atom-map fail-fast / with-comm fallback tests; "
    "with this flag the C++ DeepPotPTExpt sees inlist.mapping == "
    "nullptr and either fails fast (no with-comm artifact) or routes "
    "to with-comm (multi-rank, with-comm artifact present).",
)
parser.add_argument(
    "--null-vx",
    type=float,
    default=None,
    help="Optional initial x-velocity (units: Angstrom/ps in metal "
    "units) for LAMMPS atom type 3 atoms. Real atoms stay at v=0. "
    "Used by the NULL-type rebuild test to make NULL atoms cross the "
    "rank boundary in a few MD steps without destabilising real-atom "
    "dynamics — the deepmd model never sees NULL atoms (filtered by "
    "``select_real_atoms_coord``) so their unphysical velocity is "
    "harmless.",
)
parser.add_argument(
    "--null-vx-split",
    action="store_true",
    help="With ``--null-vx X``, split type-3 atoms into two groups by "
    "their LAMMPS atom-id parity: even ids get +X, odd ids get -X. "
    "Used by the NULL-type rebuild test to send different NULLs in "
    "opposite directions, so the cross-rank sendlist composition "
    "changes in BOTH directions per rebuild (rank 0 loses one NULL, "
    "gains another simultaneously).",
)
parser.add_argument(
    "--pair-extra",
    type=str,
    default="",
    help="Extra tokens appended to the pair_style line after the model "
    "file, e.g. 'aparam 0.25' for a numb_aparam=1 model whose uniform "
    "per-atom parameter comes from the pair_style arguments. Used by the "
    "empty-subdomain aparam regression.",
)
parser.add_argument(
    "--real-temp",
    type=float,
    default=None,
    help="Optional initial thermal temperature (Kelvin) for non-NULL "
    "atoms via ``velocity realgroup create T seed``. Each real atom "
    "gets a random thermal velocity in a different direction — used "
    "to exercise sendlist composition changes from real-atom motion "
    "rather than only from NULL motion.",
)
parser.add_argument(
    "--kokkos",
    action="store_true",
    help="Run pair_style deepmd/kk on the Kokkos CUDA device of each rank, "
    "with a full neighbor list, newton off and host communication, as the "
    "device path of LAMMPS + Kokkos runs it without a CUDA-aware MPI. Rank r "
    "takes device r modulo the visible devices, as DeepPotPTExpt does.",
)
parser.add_argument(
    "--check-halo-cadence",
    action="store_true",
    help="Check owned/ghost participation and the rebuild/reuse sequence of "
    "three Kokkos steps with --neigh-every 2.",
)
parser.add_argument(
    "--check-domain-rows",
    action="store_true",
    help="Check single-block force return with a reused or rebuilt neighbor list.",
)
args = parser.parse_args()
if args.check_halo_cadence:
    assert args.kokkos and args.nsteps == 3 and args.neigh_every == 2

cmdargs = None
if args.kokkos:
    import torch

    devices = min(comm.Get_size(), torch.cuda.device_count())
    cmdargs = ["-k", "on", "g", str(devices), "-sf", "kk", "-pk", "kokkos"]
    cmdargs += ["neigh", "full", "newton", "off", "comm", "host", "gpu/aware", "off"]
lmp = lammps(cmdargs=cmdargs)
# Fix the domain decomposition; one rank provides the complete-system reference.
lmp.command(f"processors {args.processors}")
lmp.command("units metal")
lmp.command(f"boundary {args.boundary}")
lmp.command("atom_style atomic")
# ``atom_modify map yes`` is required when single-rank dispatch goes
# through the regular artifact of a use_loc_mapping=False .pt2: the
# C++ side needs the LAMMPS global-id->local-index map to build the
# ``mapping`` tensor. It is harmless under multi-rank.  The
# ``--no-atom-map`` flag omits this line so the no-atom-map fallback
# (multi-rank with-comm path) and fail-fast (no with-comm artifact)
# branches can be exercised — LAMMPS rejects ``atom_modify map no``,
# so omitting the command is the only way to leave the map disabled.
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
# Initial velocities. Order matters: thermalize real atoms first
# (``velocity all create`` would also affect type 3, so we restrict
# it to a real-atom group), then set the NULL bias on type 3.
if args.real_temp is not None:
    lmp.command("group realgroup type 1 2")
    lmp.command(f"velocity realgroup create {args.real_temp:.6f} 12345 mom yes rot yes")
if args.null_vx is not None:
    # Restrict initial velocity to LAMMPS type 3 atoms (NULL-type
    # in the deepmd plugin's pair_coeff mapping). Real atoms stay
    # at v=0 (or thermal); only the NULL atoms get the high vx, so
    # the deepmd model's force outputs on real atoms remain bounded
    # and the NVE integrator stays stable.
    lmp.command("group nullgroup type 3")
    if args.null_vx_split:
        # Send NULL atoms with even/odd LAMMPS atom-id in opposite
        # directions. Hardcoded to the null_type fixture's NULL ids
        # (7, 8); sufficient because the runner is only used by this
        # branch's tests, not as a general utility.
        lmp.command("group null_id7 id 7")
        lmp.command("group null_id8 id 8")
        lmp.command(f"velocity null_id7 set {-args.null_vx:.6f} 0.0 0.0 units box")
        lmp.command(f"velocity null_id8 set {args.null_vx:.6f} 0.0 0.0 units box")
    else:
        lmp.command(f"velocity nullgroup set {args.null_vx:.6f} 0.0 0.0 units box")

# The Kokkos style is named explicitly, so that a plugin without it fails
# instead of falling back to the host style.
pair_style_line = f"{'deepmd/kk' if args.kokkos else 'deepmd'} {args.PB_FILE}"
if args.pair_extra:
    pair_style_line += f" {args.pair_extra}"
lmp.command(f"pair_style {pair_style_line}")
lmp.command(f"pair_coeff {args.pair_coeff}")
if args.check_domain_rows:
    check_domain_rows(lmp, args.PB_FILE, args.neigh_every > 1)
    library = lmp.lib
    lmp.close()
    library.lammps_kokkos_finalize()
    MPI.Finalize()
    raise SystemExit(0)

# Per-atom virial from the pair contribution. ``centroid/stress/atom``
# is parallel-safe (rank-local data, gathered below). LAMMPS computes
# stress*volume per atom in internal units; the parent test reverses
# the unit conversion (divide by ``constants.nktv2p``) before comparing
# against the reference virial.
lmp.command("compute virial all centroid/stress/atom NULL pair")
lmp.command("run 0")

# Optional: run additional MD steps to exercise the with-comm
# dispatch across neighbor-list rebuilds (LAMMPS rebuilds every
# 10 steps with our neigh_modify config, so any nsteps >= 10
# triggers at least one rebuild).
if args.check_halo_cadence:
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

# Gather global arrays on every rank. Also gather ``id`` and reorder
# explicitly by id rather than trusting an implicit ordering — this
# is robust against subdomain layout, empty subdomains, and any
# future LAMMPS change in gather ordering.
forces_global = lmp.gather_atoms("f", 1, 3)
ids_global = lmp.gather_atoms("id", 0, 1)
# Gather the per-atom virial across ranks. ``lmp.gather`` accepts
# named per-atom computes (``c_<id>``) and returns the global,
# id-ordered array on every rank.
virial_global = lmp.gather("c_virial", 1, 9)
pe_global = lmp.get_thermo("pe")
natoms = lmp.get_natoms()
if rank == 0:
    forces = np.array(forces_global, dtype=np.float64).reshape(natoms, 3)
    virials = np.array(virial_global, dtype=np.float64).reshape(natoms, 9)
    ids = np.array(ids_global, dtype=np.int64).reshape(natoms)
    # Sort by atom id so output is unambiguously id-ordered (id 1 first).
    order = np.argsort(ids)
    forces = forces[order]
    virials = virials[order]
    with open(args.OUTPUT, "w") as f:
        f.write(f"{pe_global:.16e}\n")
        # Each row: 3 force components followed by 9 virial components.
        for fi, vi in zip(forces, virials, strict=True):
            row = np.concatenate([fi, vi])
            f.write(" ".join(f"{v:.16e}" for v in row) + "\n")

# Release the model and Kokkos runtime before finalizing their communicator.
library = lmp.lib
lmp.close()
if args.kokkos:
    library.lammps_kokkos_finalize()
MPI.Finalize()
