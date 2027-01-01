# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independently contract force-first virials with per-atom velocities."""

import sys
from pathlib import (
    Path,
)

import numpy as np
from mpi4py import (
    MPI,
)

from tests.cases.data import (
    water,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_ORDER,
    Lammps,
    atomic_lammps_commands,
    centroid_virials,
    gather,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)


def main() -> None:
    data, model = map(Path, sys.argv[1:])
    ref = read_expected_ref(model.with_suffix(".expected"))["pbc"]
    velocity = np.array(
        [
            [1, 2, 3],
            [2, -3, 0.1],
            [-0.2, 1, 4],
            [2.75, 0.5, -2.5],
            [-0.8, 0.33, 1.44],
            [3, -2, -1.1],
        ]
    )
    mass = np.where(water.TYPE_OH == 1, 16.0, 2.0)
    # LAMMPS metal units convert amu (Å/ps)^2 to eV.
    kinetic = 0.5 * 1.0364269e-4 * mass * np.sum(velocity**2, axis=1)
    potential = ref["expected_e"].ravel()
    convection = (potential + kinetic) @ velocity
    virial = ref["expected_v"].reshape(-1, 3, 3)
    interaction = np.einsum("iba,ib->a", virial, velocity)
    assert not np.allclose(interaction, np.einsum("iab,ib->a", virial, velocity))
    expected = np.concatenate((convection + interaction, convection))
    lengths = water.BOX[1:6:2] - water.BOX[:6:2]

    comm = MPI.COMM_WORLD
    with Lammps(comm=comm, cmdargs=["-log", "none"]) as lmp:
        lmp.command(f"processors {comm.size} 1 1")
        lmp.commands_list(atomic_lammps_commands(data, atom_map="yes"))
        for atom, (vx, vy, vz) in enumerate(velocity, 1):
            lmp.command(f"set atom {atom} vx {vx} vy {vy} vz {vz}")
        lmp.commands_list(
            [
                f"pair_style deepmd {model}",
                "pair_coeff * *",
                "compute k all ke/atom",
                "compute p all pe/atom pair",
                "compute v all centroid/stress/atom NULL pair",
                "compute j all heat/flux k p v",
                "variable density equal c_j[1]/vol",
                "thermo_style custom step pe c_j[*] v_density",
            ]
        )
        owners = []
        for shift in (0, lengths[0] / 2):
            if shift:
                lmp.command(f"displace_atoms all move {shift} 0 0 units box")
            lmp.command("run 0")
            ids = lmp.numpy.extract_atom("id")[: lmp.extract_setting("nlocal")]
            owners.append(comm.allgather(sorted(ids.tolist())))
            np.testing.assert_allclose(
                gather(lmp, "v", 3), velocity, atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                gather(lmp, "c_k", 1).ravel(), kinetic, atol=1e-14, rtol=1e-12
            )
            np.testing.assert_allclose(
                gather(lmp, "c_p", 1).ravel(), potential, atol=1e-9, rtol=1e-8
            )
            np.testing.assert_allclose(
                centroid_virials(lmp),
                virial.reshape(-1, 9)[:, CENTROID_ORDER],
                atol=1e-9,
                rtol=1e-8,
            )
            np.testing.assert_allclose(
                lmp.numpy.extract_compute("j", 0, 1)[:6], expected, atol=1e-9, rtol=1e-8
            )
            np.testing.assert_allclose(
                lmp.extract_variable("density", None, 0),
                expected[0] / lengths.prod(),
                atol=1e-11,
                rtol=1e-8,
            )
        assert owners[0] == owners[1][::-1]


if __name__ == "__main__":
    main()
