# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the SE(A) AOTInductor archive against the same water reference as .pth."""

from pathlib import (
    Path,
)

import pytest
import water_reference as water
from lammps_test_utils import (
    check_water,
    require_backend,
)

pb_file = Path(__file__).parents[2] / "tests" / "infer" / "deeppot_sea.pt2"


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    return water.write_inputs(tmp_path_factory.mktemp("water"))


@pytest.mark.parametrize(("system", "units", "coeff"), water.SINGLE_CASES)
def test_pair_deepmd(
    data: dict[str, Path], system: str, units: str, coeff: str
) -> None:
    check_water(
        data[system], pb_file, water.SEA, units=units, coeff=coeff, atom_map="no"
    )
