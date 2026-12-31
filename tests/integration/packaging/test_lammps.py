# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the installed wheel's LAMMPS plugin and i-PI client with water."""

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.paths import (
    DEPLOYMENT_INPUTS,
)


@pytest.mark.skipif(
    os.environ.get("CIBUILDWHEEL") != "1", reason="Requires the installed LAMMPS wheel"
)
def test_lammps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.cli.main import (
        main,
    )
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.export.serialization import (
        export_model_record,
    )
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.resources import (
        resource,
    )

    monkeypatch.chdir(tmp_path)
    main(["skills", "example", "water"])
    water = tmp_path / "water"
    data = load_dp_model(str(DEPLOYMENT_INPUTS / "deeppot_sea.yaml"))
    export_model_record(str(water / "model.pt2"), data, do_atomic_virial=True)
    # Continue from the packaged static frame to exercise a second force call.
    subprocess.run(
        ["lmp", "-var", "tag", "static", "-log", "static.log"],
        cwd=water,
        input=(
            "include deployment/lammps/in.lammps\n"
            "velocity all create 330.0 23456789\n"
            "fix integrate all nve\n"
            "timestep 0.0005\n"
            "run 1\n"
            "write_dump all custom moved.dump id type x y z fx fy fz "
            "modify sort id format float %.17g\n"
        ),
        text=True,
        check=True,
    )
    checker = resource("_skills") / "lammps-deepmd/assets/check_water.py"
    subprocess.run(
        [sys.executable, checker, "model.pt2", "static"], cwd=water, check=True
    )

    # NVE keeps the box fixed. Check forces in atom ID order after the atoms
    # move, when the pressure also includes a kinetic contribution.
    static = np.loadtxt(water / "static.dump", skiprows=9)
    moved = np.loadtxt(water / "moved.dump", skiprows=9)
    np.testing.assert_array_equal(moved[:, :2], static[:, :2])
    assert not np.allclose(moved[:, 2:5], static[:, 2:5])
    cell = np.load(water / "datasets/water/tiny/set.000/box.npy")[:1]
    types = moved[:, 1].astype(int) - 1
    with DeepPot(str(water / "model.pt2")) as model:
        energy, forces, _ = model.eval(moved[:, 2:5], cell, types)
    assert np.max(np.abs(static[:, 5:] - forces[0])) > 1e-5
    np.testing.assert_allclose(
        moved[:, 5:], forces[0], rtol=0, atol=1e-5, equal_nan=False
    )

    from ase import (
        Atoms,
    )
    from ase.calculators.socketio import (
        SocketIOCalculator,
    )

    # Exercise dp_ipi with the same frozen model in a fresh host process.
    def launch_driver(
        atoms: Atoms,
        properties: list[str],
        port: int | None,
        unixsocket: str | None,
    ) -> subprocess.Popen:
        bound_port = calc.server.serversocket.getsockname()[1]
        atoms.write(water / "moved.xyz", format="xyz")
        config = {
            "verbose": False,
            "use_unix": False,
            "port": bound_port,
            "host": "127.0.0.1",
            "graph_file": "model.pt2",
            "coord_file": "moved.xyz",
            "atom_type": {"O": 0, "H": 1},
        }
        (water / "ipi.json").write_text(json.dumps(config))
        return subprocess.Popen(["dp_ipi", "ipi.json"], cwd=water)

    with SocketIOCalculator(launch_client=launch_driver, port=0, timeout=30) as calc:
        atoms = Atoms(
            symbols=["O" if atom_type == 0 else "H" for atom_type in types],
            positions=moved[:, 2:5],
            cell=cell.reshape(3, 3),
            pbc=True,
            calculator=calc,
        )
        np.testing.assert_allclose(
            atoms.get_potential_energy(),
            energy.item(),
            rtol=1e-6,
            atol=1e-4,
            equal_nan=False,
        )
        np.testing.assert_allclose(
            atoms.get_forces(), forces[0], rtol=1e-6, atol=1e-5, equal_nan=False
        )
        calc.server.protocol.end()
        assert calc.server.proc.wait(timeout=30) == 0
