# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin graph inference with and without ZBL bridging."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
from dpa4_spin_harness import (
    check_mpi,
    check_single_rank,
)
from expected_ref import (
    read_expected_ref,
)
from lammps_test_utils import (
    require_backend,
    requires_mpi,
)
from write_lmp_data import (
    write_lmp_data_spin,
)


@pytest.fixture(
    scope="module", params=["deeppot_dpa4_spin_graph", "deeppot_dpa4_spin_zbl_graph"]
)
def model(request: pytest.FixtureRequest) -> Path:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    archive = Path(__file__).parents[2] / "tests" / "infer" / f"{request.param}.pt2"
    if not archive.is_file():
        pytest.skip(f"Missing {archive.name}")
    return archive


@pytest.fixture(scope="module")
def reference(model: Path) -> dict[str, np.ndarray]:
    return read_expected_ref(model.with_suffix(".expected"))["lammps"]


@pytest.fixture(scope="module")
def data_files(
    model: Path,
    reference: dict[str, np.ndarray],
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp(model.stem)
    data_file = directory / "spin.lmp"
    variant = directory / "split.lmp"
    box = np.zeros(9)
    box[1:6:2] = np.diag(reference["box"].reshape(3, 3))
    coord = reference["coord"].reshape(-1, 3).copy()
    spin = reference["spin"].reshape(-1, 3)
    types = reference["atype"].astype(int) + 1
    write_lmp_data_spin(box, coord, spin, types, data_file)
    if "zbl" in model.stem:
        # Place the close Ni pair on opposite sides of the domain boundary.
        coord[:, 0] = np.mod(coord[:, 0] - 5.9, box[1])
        lo, hi = sorted(coord[:2, 0])
        assert lo < box[1] / 2 < hi
    else:
        # All atoms belong to rank 0. Rank 1 receives Ni ghosts near the
        # x=30 boundary while rank 2 receives periodic O images at x=90.
        box[1] = 90
        coord[:2, 0] += 14
    write_lmp_data_spin(box, coord, spin, types, variant)
    return data_file, variant


def test_pair_deepspin(
    model: Path,
    data_files: tuple[Path, Path],
    reference: dict[str, np.ndarray],
) -> None:
    check_single_rank(data_files[0], model, reference)


@requires_mpi
@pytest.mark.parametrize("pair_style", ["deepspin", "dpa4spin"])
@pytest.mark.parametrize("split", [False, True], ids=["base", "split"])
def test_pair_deepspin_mpi_matches_single_rank(
    model: Path, data_files: tuple[Path, Path], pair_style: str, split: bool
) -> None:
    ranks = 3 if split and "zbl" not in model.stem else 2
    check_mpi(data_files[split], model, pair_style, ranks)
