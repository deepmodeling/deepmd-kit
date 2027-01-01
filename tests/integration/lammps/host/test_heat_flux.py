# SPDX-License-Identifier: LGPL-3.0-or-later
"""LAMMPS energy current from nonsymmetric atomic virials."""

from pathlib import (
    Path,
)

import pytest

from tests.integration.lammps.fixtures.launch import (
    run_mpi,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)


@pytest.mark.mpi
@pytest.mark.parametrize("ranks", [1, 2])
def test_heat_flux(water_data: dict[str, Path], ranks: int) -> None:
    """A half-cell translation exchanges owners and preserves the energy current."""
    model = MODEL_DIR / "deeppot_dpa4_graph.pt2"
    run_mpi("heat_flux", ranks, water_data["metal"], model)
