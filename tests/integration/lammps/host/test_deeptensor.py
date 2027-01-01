# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom tensors for two water molecules across a periodic boundary."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data.paths import (
    REFERENCE,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    Lammps,
    atomic_lammps_commands,
)

TENSOR_CASE = REFERENCE / "tensor" / "case.json"


def _atomic_tensor(lmp: Lammps) -> np.ndarray:
    from lammps import (
        LMP_STYLE_ATOM,
        LMP_TYPE_ARRAY,
    )

    return lmp.numpy.extract_compute("tensor", LMP_STYLE_ATOM, LMP_TYPE_ARRAY)


@pytest.mark.parametrize(
    ("task", "units", "group"),
    [
        ("dipole", "metal", "all"),
        ("dipole", "si", "first"),
        ("polar", "si", "all"),
    ],
)
def test_compute_deeptensor_atom(
    tmp_path: Path, water_data: dict[str, Path], task: str, units: str, group: str
) -> None:
    """Check all tensor columns by atom ID, including a model without derivatives."""
    model = MODEL_DIR / f"deeptensor_{task}.pt2"
    expected = np.array(json.loads(TENSOR_CASE.read_text())[task])
    data = water_data[units]
    length = constants.dist_metal2si if units == "si" else 1.0

    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data, units))
        if group == "first":
            # The second oxygen contributes across the boundary but has no output.
            lmp.command("group first id 1:3")
            expected[3:] = 0.0
        lmp.commands_list(
            [
                # A 1 Å pair cutoff omits the other oxygen. The tensor list
                # needs its own 4 Å cutoff plus a 2 Å neighbor skin.
                f"pair_style zero {length}",
                "pair_coeff * *",
                f"comm_modify cutoff {6.0 * length}",
                f"compute tensor {group} deeptensor/atom {model}",
            ]
        )
        if units == "metal":
            # The first dump sees the molecules 3.6 Å farther apart than
            # the second. Neither group exceeds half the 2 Å skin from
            # its position at neighbor rebuild. Step 4 restores the reference.
            lmp.commands_list(
                [
                    "unfix 1",
                    "reset_timestep 1",
                    "neigh_modify every 1 delay 0 check yes",
                    "group left id 1:3",
                    "group right id 4:6",
                    "displace_atoms left move -0.9 0 0 units box",
                    "displace_atoms right move 0.9 0 0 units box",
                    # A change of skin also changes the list radius.
                    "neighbor 0.1 bin",
                    "run 0",
                    "neighbor 2.0 bin",
                    "fix lx left move wiggle -0.9 0 0 0.002 units box",
                    "fix rx right move wiggle 0.9 0 0 0.002 units box",
                    f"dump moments all custom 2 {tmp_path / 'moments'} id c_tensor[*]",
                    "dump_modify moments sort id format float %.17g",
                    "run 3",
                    "undump moments",
                ]
            )
            assert lmp.get_thermo("nbuild") == 0
            frames = (tmp_path / "moments").read_text().split("ITEM: TIMESTEP\n")[1:]
            assert [int(frame.splitlines()[0]) for frame in frames] == [2, 4]
            first, last = (np.loadtxt(frame.splitlines()[8:]) for frame in frames)
            for frame in (first, last):
                np.testing.assert_array_equal(
                    frame[:, 0], np.arange(1, len(expected) + 1)
                )
            assert not np.allclose(first[:, 1:], last[:, 1:])
            np.testing.assert_allclose(last[:, 1:], expected, rtol=0, atol=1e-11)
        else:
            lmp.commands_list(
                [
                    "compute total all reduce sum c_tensor[1]",
                    "thermo_style custom step c_total",
                    "run 0",
                ]
            )
        ids = lmp.numpy.extract_atom("id")[: lmp.get_natoms()]
        tensor = _atomic_tensor(lmp)
        # Both models report label units independently of the cell units.
        np.testing.assert_allclose(tensor, expected[ids - 1], rtol=0, atol=1e-11)


def test_deeptensor_pair_cutoffs(water_data: dict[str, Path]) -> None:
    """Changing only the O-H pair cutoff must preserve the water dipoles."""
    model = MODEL_DIR / "deeptensor_dipole.pt2"
    expected = np.array(json.loads(TENSOR_CASE.read_text())["dipole"])
    data = water_data["metal"]

    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data))
        lmp.commands_list(
            [
                "neighbor 0.1 bin",
                "pair_style zero 4.0 full",
                "pair_coeff * *",
                f"compute tensor all deeptensor/atom {model}",
                "compute total all reduce sum c_tensor[1]",
                "thermo_style custom step c_total",
            ]
        )
        # Only the first run can share the pair list. The maximum pair
        # cutoff, neighbor skin and positions stay fixed across both runs.
        for cutoff in (4.0, 0.1):
            lmp.commands_list([f"pair_coeff 1 2 {cutoff}", "run 0"])
            ids = lmp.numpy.extract_atom("id")[: lmp.get_natoms()]
            tensor = _atomic_tensor(lmp)
            np.testing.assert_allclose(tensor, expected[ids - 1], rtol=0, atol=1e-11)
