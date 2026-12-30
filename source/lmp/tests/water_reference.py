# SPDX-License-Identifier: LGPL-3.0-or-later
"""Six-atom water inputs and reference predictions in DeepPot units and order."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
from lammps_test_utils import (
    write_water_data_variants,
)

BOX = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
COORD = np.array(
    [
        [12.83, 2.56, 2.18],
        [12.09, 2.87, 2.74],
        [0.25, 3.32, 1.68],
        [3.36, 3.00, 1.81],
        [3.51, 2.51, 2.60],
        [4.27, 3.22, 1.56],
    ]
)
TYPE_OH = np.array([1, 2, 2, 1, 2, 2])

SINGLE_CASES = [
    pytest.param("metal", "metal", "* *", id="metal"),
    pytest.param("type-map", "metal", "* * H O", id="type-map"),
    pytest.param("real", "real", "* *", id="real"),
    pytest.param("si", "si", "* *", id="si"),
]


def write_inputs(directory: Path, *, extra_type: bool) -> dict[str, Path]:
    """Write the two water molecules with each type order and distance unit."""
    data = directory / "water.lmp"
    reversed_types = directory / "water_ho.lmp"
    si = directory / "water.si"
    coord, oh, ho = COORD, TYPE_OH, 3 - TYPE_OH
    if extra_type:
        # An unmapped third type just 0.1 Å from oxygen must contribute nothing.
        coord = np.vstack([coord, [3.46, 3.00, 1.81]])
        oh, ho = np.append(oh, 3), np.append(ho, 3)
    write_water_data_variants(BOX, coord, oh, ho, data, reversed_types, si)
    return {"metal": data, "real": data, "type-map": reversed_types, "si": si}


SEA = {
    "expected_e": np.array(
        [
            -93.016873944029,
            -185.923296645958,
            -185.927096544970,
            -93.019371018039,
            -185.926179995548,
            -185.924351901852,
        ]
    ),
    "expected_f": np.array(
        [
            0.006277522211,
            -0.001117962774,
            0.000618580445,
            0.009928999655,
            0.003026035654,
            -0.006941982227,
            0.000667853212,
            -0.002449963843,
            0.006506463508,
            -0.007284129115,
            0.000530662205,
            -0.000028806821,
            0.000068097781,
            0.006121331983,
            -0.009019754602,
            -0.009658343745,
            -0.006110103225,
            0.008865499697,
        ]
    ).reshape(6, 3),
    "expected_v": np.array(
        [
            -0.000155238009,
            0.000116605516,
            -0.007869862476,
            0.000465578340,
            0.008182547185,
            -0.002398713212,
            -0.008112887338,
            -0.002423738425,
            0.007210716605,
            -0.019203504012,
            0.001724938709,
            0.009909211091,
            0.001153857542,
            -0.001600015103,
            -0.000560024090,
            0.010727836276,
            -0.001034836404,
            -0.007973454377,
            -0.021517399106,
            -0.004064359664,
            0.004866398692,
            -0.003360038617,
            -0.007241406162,
            0.005920941051,
            0.004899151657,
            0.006290788591,
            -0.006478820311,
            0.001921504710,
            0.001313470921,
            -0.000304091236,
            0.001684345981,
            0.004124109256,
            -0.006396084465,
            -0.000701095618,
            -0.006356507032,
            0.009818550859,
            -0.015230664587,
            -0.000110244376,
            0.000690319396,
            0.000045953023,
            -0.005726548770,
            0.008769818495,
            -0.000572380210,
            0.008860603423,
            -0.013819348050,
            -0.021227082558,
            -0.004977781343,
            0.006646239696,
            -0.005987066507,
            -0.002767831232,
            0.003746502525,
            0.007697590397,
            0.003746130152,
            -0.005172634748,
        ]
    ).reshape(6, 9),
}
