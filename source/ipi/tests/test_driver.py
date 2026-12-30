# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate a periodic water system through the ASE socket calculator."""

import json
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest
from ase import (
    Atoms,
)
from ase.calculators.calculator import (
    FileIOCalculator,
)
from ase.calculators.socketio import (
    SocketIOCalculator,
)
from driver_session import (
    MODEL,
)


class DPiPICalculator(FileIOCalculator):
    def __init__(self, use_unix: bool) -> None:
        self.xyz_file = "test_ipi.xyz"
        config = {
            "verbose": False,
            "use_unix": use_unix,
            "port": 31415,
            "host": "localhost",
            "graph_file": str(MODEL),
            "coord_file": self.xyz_file,
            "atom_type": {"O": 0, "H": 1},
        }
        Path("config.json").write_text(json.dumps(config))
        super().__init__(command="dp_ipi config.json", label="config.json")

    def write_input(self, atoms: Atoms, **kwargs: object) -> None:
        atoms.write(self.xyz_file, format="xyz")


@pytest.mark.parametrize(
    ("use_unix", "unwrap"),
    [
        pytest.param(True, False, id="unix"),
        pytest.param(False, False, id="tcp"),
        pytest.param(False, True, id="tcp-unwrapped"),
    ],
)
def test_ase_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_unix: bool,
    unwrap: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    coords = np.array(
        [
            [12.83, 2.56, 2.18],
            [12.09, 2.87, 2.74],
            [0.25, 3.32, 1.68],
            [3.36, 3.00, 1.81],
            [3.51, 2.51, 2.60],
            [4.27, 3.22, 1.56],
        ]
    )
    cell = np.eye(3, dtype=np.float64) * 13.0
    if unwrap:
        # The driver must normalize coordinates displaced by multiple cells.
        shifts = np.array([3, -3, 3])[:, None] * cell
        coords[:3] += shifts
        coords[3:] -= shifts
    expected_e = np.array(
        [
            -93.016873944029,
            -185.923296645958,
            -185.927096544970,
            -93.019371018039,
            -185.926179995548,
            -185.924351901852,
        ]
    )
    expected_f = np.array(
        [
            [0.006277522211, -0.001117962774, 0.000618580445],
            [0.009928999655, 0.003026035654, -0.006941982227],
            [0.000667853212, -0.002449963843, 0.006506463508],
            [-0.007284129115, 0.000530662205, -0.000028806821],
            [0.000068097781, 0.006121331983, -0.009019754602],
            [-0.009658343745, -0.006110103225, 0.008865499697],
        ]
    )
    with SocketIOCalculator(
        DPiPICalculator(use_unix),
        log=sys.stdout,
        unixsocket="localhost" if use_unix else None,
    ) as calc:
        water = Atoms("OHHOHH", positions=coords, cell=cell, calculator=calc)
        energy = water.get_potential_energy()
        forces = water.get_forces()
    np.testing.assert_almost_equal(forces, expected_f, decimal=6)
    np.testing.assert_almost_equal(energy, expected_e.sum(), decimal=6)
