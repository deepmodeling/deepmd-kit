# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the native-spin pair style through a CUDA Kokkos plugin.

Each MPI process uses the same GPU, so two-rank coverage needs only one device.
Host-staged communication deliberately does not require CUDA-aware MPI.
"""

from __future__ import (
    annotations,
)

import argparse
import json
from pathlib import (
    Path,
)

from lammps import (
    LMP_STYLE_GLOBAL,
    LMP_TYPE_VECTOR,
    lammps,
)
from mpi4py import (
    MPI,
)

from tests.integration.lammps.drivers.session import (
    LammpsRuntime,
)
from tests.integration.lammps.fixtures.pair import (
    centroid_virials,
    gather,
)
from tests.integration.lammps.fixtures.spin import (
    set_pair_scale,
)


def _snapshot(lmp: lammps, virial: bool = False) -> dict:
    """Collect atom-ID-ordered outputs at the current timestep."""
    # The pressure compute restricted to the pair reports the global pair
    # virial (xx, yy, zz, xy, xz, yz) over the volume in pressure units; the
    # volume over nktv2p turns it into eV (units metal).
    pressure = lmp.extract_compute("pvirial", LMP_STYLE_GLOBAL, LMP_TYPE_VECTOR)
    volume = lmp.get_thermo("vol") / lmp.extract_global("nktv2p")
    snapshot = {
        "step": int(lmp.get_thermo("step")),
        "ids": list(lmp.gather_atoms("id", 0, 1)),
        "force": gather(lmp, "f", 3).tolist(),
        "magnetic_force": gather(lmp, "c_fmprop", 3).tolist(),
        "spin": gather(lmp, "c_spprop", 4).tolist(),
        "energy": lmp.get_thermo("pe"),
        "global_virial": [volume * pressure[k] for k in range(6)],
    }
    if virial:
        snapshot["virial"] = centroid_virials(lmp, "c_vatom").tolist()
    return snapshot


def _trajectory(lmp: lammps) -> dict:
    frame = _snapshot(lmp)
    comm = lmp.get_mpi_comm()
    local = lmp.extract_setting("nlocal")
    ids = lmp.numpy.extract_atom("id")[:local].tolist()
    owners = {
        atom: rank for rank, group in enumerate(comm.allgather(ids)) for atom in group
    }
    frame["owners"] = [owners[atom] for atom in frame["ids"]]
    for key, field in (("positions", "x"), ("velocities", "v")):
        frame[key] = list(lmp.gather_atoms(field, 1, 3))
    return frame


def _run(lmp: lammps, args: argparse.Namespace, overlay: bool = False) -> dict:
    comm = MPI.COMM_WORLD
    assert lmp.get_mpi_comm().size == args.ranks
    pair = "dpa4spin/kk"
    atom = "spin/kk"
    integrator = "verlet/kk"
    # The generic host fix marks all atom arrays as host-modified, including
    # magnetic-force DualViews. Kokkos NVE modifies only positions and velocities.
    nve_style = "nve/kk"
    assert lmp.has_style("pair", pair), f"Missing plugin pair style {pair}"
    substyle = f"{pair} {args.model.resolve()}"
    if overlay:
        style = "hybrid/overlay/kk"
        pair_command = f"pair_style {style} {substyle} {substyle}"
        coefficients = [f"pair_coeff * * {pair} {i} Ni O" for i in (1, 2)]
    else:
        style = pair
        pair_command = f"pair_style {substyle}"
        coefficients = ["pair_coeff * * Ni O"]
    for command in (
        "units metal",
        f"processors {comm.size} 1 1",
        f"atom_style {atom}",
        "atom_modify map yes",
        f"read_data {args.data.resolve()}",
        # No global -sf kk: select the matching integrator explicitly too.
        f"run_style {integrator}",
        "mass 1 58.6934",
        "mass 2 15.9994",
        pair_command,
        *coefficients,
        "neighbor 1.0 bin",
        "compute fmprop all property/atom fmx fmy fmz",
        "compute spprop all property/atom spx spy spz sp",
        "compute pvirial all pressure NULL pair",
        *(
            ("neigh_modify every 2 delay 0 check no", f"fix integrate all {nve_style}")
            if args.cadence
            else ()
        ),
        "run 0",
    ):
        lmp.command(command)
    assert lmp.extract_global("pair_style") == style
    assert lmp.extract_global("atom_style") == atom
    assert lmp.eval(f"is_active(run_style,{integrator})") == 1
    result = {
        "newton_pair": lmp.extract_setting("newton_pair"),
        "local_counts": comm.allgather(lmp.extract_setting("nlocal")),
        "ghost_counts": comm.allgather(lmp.extract_setting("nghost")),
        "snapshots": [_trajectory(lmp) if args.cadence else _snapshot(lmp)],
    }
    if args.cadence:
        result["neighbor_ages"] = [lmp.extract_setting("neigh_ago")]
        result["local_count_history"] = [result["local_counts"]]
        for _ in range(3):
            lmp.command("run 1 pre no post no")
            result["snapshots"].append(_trajectory(lmp))
            result["neighbor_ages"].append(lmp.extract_setting("neigh_ago"))
            result["local_count_history"].append(
                comm.allgather(lmp.extract_setting("nlocal"))
            )
        return result
    # Repeated computes expose stale ghost magnetic-force accumulation.
    for _ in range(2):
        lmp.command("run 0")
        result["snapshots"].append(_snapshot(lmp))
    # A per-atom centroid virial switches the graph build and the operator to
    # their source-attributed path; the snapshots above cover the path without
    # it. A compute defined between runs is scheduled by every later run.
    lmp.command("compute vatom all centroid/stress/atom NULL pair")
    result["virial_snapshots"] = []
    for _ in range(2):
        lmp.command("run 0")
        result["virial_snapshots"].append(_snapshot(lmp, virial=True))
    if not overlay:
        set_pair_scale(lmp, 2.75)
        lmp.command("run 0")
        result["scaled"] = _snapshot(lmp, virial=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument(
        "--cadence",
        action="store_true",
        help="Run only the plain pair style over three steps with a two-step "
        "neighbor cadence.",
    )
    args = parser.parse_args()
    assert MPI.COMM_WORLD.size == args.ranks, (
        f"Expected {args.ranks} MPI ranks, got {MPI.COMM_WORLD.size}: "
        f"{MPI.Get_library_version()}"
    )
    results = {}
    with LammpsRuntime(kokkos=True) as runtime:
        cases = [("pair", False, False)]
        if not args.cadence:
            cases.append(("overlay", True, False))
            if args.ranks > 1:
                cases.append(("overlay_newton", True, True))
        for name, overlay, newton in cases:
            with runtime.open(newton=newton) as lmp:
                results[name] = _run(lmp, args, overlay)
        if MPI.COMM_WORLD.rank == 0:
            args.output.write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
