# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate periodic water through ASE's i-PI socket calculator."""

import json
import os
import subprocess
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.data.water import (
    BOX,
    COORD,
)
from ...cases.deployment.expected import (
    read_expected_ref,
)
from .driver_session import (
    water_model,
)


@pytest.mark.parametrize("use_unix", [True, False], ids=["unix", "tcp"])
def test_ase_socket(tmp_path: Path, use_unix: bool) -> None:
    from ase import (
        Atoms,
    )
    from ase.calculators.socketio import (
        SocketIOCalculator,
    )

    def launch_driver(
        atoms: Atoms,
        properties: list[str],
        port: int | None,
        unixsocket: str | None,
    ) -> subprocess.Popen:
        # ASE binds port zero before launching the client. Read the assigned
        # port from the listener so concurrent test runs cannot claim it.
        if unixsocket is None:
            port = calc.server.serversocket.getsockname()[1]
        atoms.write(tmp_path / "water.xyz", format="xyz")
        config = {
            "verbose": False,
            "use_unix": unixsocket is not None,
            "port": port or 0,
            "host": unixsocket or "127.0.0.1",
            "graph_file": str(water_model()),
            "coord_file": "water.xyz",
            "atom_type": {"O": 0, "H": 1},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        return subprocess.Popen(["dp_ipi", "config.json"], cwd=tmp_path)

    reference = read_expected_ref(water_model().with_suffix(".expected"))["pbc"]
    cell = np.diag(BOX[1:6:2]).astype(np.float64)
    with SocketIOCalculator(
        launch_client=launch_driver,
        port=None if use_unix else 0,
        unixsocket=f"dpmd_ase_{os.getpid()}" if use_unix else None,
        timeout=30,
    ) as calc:
        water = Atoms("OHHOHH", cell=cell, pbc=True, calculator=calc)
        virial = reference["expected_v"].reshape(-1, 3, 3).sum(axis=0)
        stress = -(virial + virial.T) / (2 * water.get_volume())
        assert np.linalg.norm(stress) > 1e-9
        shifts = np.array([3, -3, 3])[:, None] * cell
        for coords in (COORD, COORD + np.vstack((shifts, -shifts))):
            water.positions = coords
            np.testing.assert_almost_equal(
                water.get_potential_energy(), reference["expected_e"].sum(), decimal=6
            )
            np.testing.assert_almost_equal(
                water.get_forces(), reference["expected_f"].reshape(-1, 3), decimal=6
            )
            np.testing.assert_allclose(
                water.get_stress(voigt=False), stress, rtol=1e-6, atol=1e-10
            )
        calc.server.protocol.end()
        assert calc.server.proc.wait(timeout=30) == 0
