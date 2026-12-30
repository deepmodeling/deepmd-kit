# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin graph inference with and without ZBL bridging."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from . import (
    constants,
)
from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .mpi import (
    run_pair,
)
from .pair import (
    CENTROID_ORDER,
    Lammps,
)
from .spin import (
    spin_commands,
)
from .systems import (
    write_lmp_data,
)


@pytest.fixture(
    scope="module", params=["deeppot_dpa4_spin_graph", "deeppot_dpa4_spin_zbl_graph"]
)
def model(request: pytest.FixtureRequest) -> Path:
    return MODEL_DIR / f"{request.param}.pt2"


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
    write_lmp_data(box, coord, types, data_file, spin=spin)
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
    write_lmp_data(box, coord, types, variant, spin=spin)
    return data_file, variant


def test_pair_deepspin(
    model: Path,
    data_files: tuple[Path, Path],
    reference: dict[str, np.ndarray],
) -> None:
    data_file = data_files[0]
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(spin_commands(data_file, model, "deepspin"))
        lmp.commands_list(
            [
                "compute eatom all pe/atom pair",
                "compute p all pressure NULL pair",
                "compute v all centroid/stress/atom NULL pair",
                "compute totals all reduce sum c_eatom c_v[1]",
                "thermo_style custom step pe c_totals[1] c_totals[2] c_p[*]",
                "run 0",
            ]
        )
        assert lmp.get_thermo("pe") == pytest.approx(reference["e"].item())
        np.testing.assert_allclose(
            lmp.gather_atoms("f", 1, 3), reference["f"], atol=1e-8, rtol=0
        )
        # LAMMPS expresses magnetic forces as precession frequencies.
        magnetic = np.array(lmp.gather("c_fmprop", 1, 3)).reshape(-1, 3)
        spin_norm = np.linalg.norm(reference["spin"].reshape(-1, 3), axis=1)
        expected = (
            reference["fm"].reshape(-1, 3) * (spin_norm / constants.HBAR_METAL)[:, None]
        )
        np.testing.assert_allclose(magnetic, expected, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(magnetic[reference["atype"] == 1], 0)
        np.testing.assert_allclose(
            lmp.gather("c_eatom", 1, 1), reference["ae"], atol=1e-8, rtol=1e-8
        )

        # LAMMPS reports centroid stresses in pressure units times volume.
        virial = reference["av"].reshape(-1, 9)[:, CENTROID_ORDER]
        pressure = lmp.numpy.extract_compute("p", 0, 1)[:6] / constants.nktv2p
        np.testing.assert_allclose(
            pressure,
            virial[:, :6].sum(axis=0) / lmp.get_thermo("vol"),
            atol=1e-8,
            rtol=1e-8,
        )
        stress = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
        np.testing.assert_allclose(
            -stress / constants.nktv2p, virial, atol=1e-8, rtol=1e-8
        )
        lmp.command("run 1")


@pytest.mark.mpi
@pytest.mark.parametrize(
    "pair_style,split",
    [("deepspin", False), ("deepspin", True), ("dpa4spin", True)],
)
def test_pair_deepspin_mpi_matches_single_rank(
    model: Path, data_files: tuple[Path, Path], pair_style: str, split: bool
) -> None:
    nprocs = 3 if split and "zbl" not in model.stem else 2
    single, multi = [
        run_pair(
            data_files[split],
            model,
            nprocs=ranks,
            runner="run_mpi_native_spin.py",
            args=["--pair-style", pair_style],
            timeout=120,
        )
        for ranks in (1, nprocs)
    ]
    for key in ("pe", "forces", "force_mag"):
        if key != "pe":
            assert np.abs(multi[key]).max() > 1e-6
        np.testing.assert_allclose(
            multi[key], single[key], rtol=1e-10, atol=1e-10, err_msg=key
        )
