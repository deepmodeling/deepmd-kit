# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate a periodic C-N pair through ASE's i-PI socket calculator."""

import json
import os
import subprocess
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.integration.ipi.driver_session import (
    REFERENCE_FRAMES,
    trained_model,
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
        atoms.write(tmp_path / "atoms.xyz", format="xyz")
        config = {
            "verbose": False,
            "use_unix": unixsocket is not None,
            "port": port or 0,
            "host": unixsocket or "127.0.0.1",
            "graph_file": str(trained_model()),
            "coord_file": "atoms.xyz",
            "atom_type": {"C": 0, "N": 1},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        return subprocess.Popen(["dp_ipi", "config.json"], cwd=tmp_path)

    with np.load(REFERENCE_FRAMES) as data:
        cell = data["box"][0].reshape(3, 3)
        positions = data["coord"][0]
        energy = data["energy"][0, 0]
        force = data["force"][0]
        virial = data["virial"][0].reshape(3, 3)
    with SocketIOCalculator(
        launch_client=launch_driver,
        port=None if use_unix else 0,
        unixsocket=f"dpmd_ase_{os.getpid()}" if use_unix else None,
        timeout=30,
    ) as calc:
        pair = Atoms("CN", cell=cell, pbc=True, calculator=calc)
        stress = -(virial + virial.T) / (2 * pair.get_volume())
        assert np.linalg.norm(stress) > 1e-9
        for coords in (
            positions,
            positions + np.array([[3, -3, 3], [-3, 3, -3]]) @ cell,
        ):
            pair.positions = coords
            np.testing.assert_allclose(pair.get_potential_energy(), energy, atol=1e-8)
            np.testing.assert_allclose(pair.get_forces(), force, rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(
                pair.get_stress(voigt=False), stress, rtol=1e-6, atol=1e-10
            )
        calc.server.protocol.end()
        assert calc.server.proc.wait(timeout=30) == 0
