# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 graph inference through the LAMMPS deepmd pair style.

The generated archive has sel=1. Single-rank results are compared with
the eager full-graph model with sel=20 on the same coordinates and weights.
Multi-rank runs use the embedded communication program and exchange ghost
features between interaction blocks.
"""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import constants
import numpy as np
import pytest
from expected_ref import (
    read_expected_ref,
)
from lammps import lammps as Lammps
from lammps_test_utils import (
    atomic_lammps_commands,
    check_empty_graph_rank,
    check_graph_mpi,
    remove_test_files,
    require_backend,
    requires_mpi,
    run_pressure,
    write_water_data_variants,
)
from write_lmp_data import (
    write_lmp_data,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

pb_file = Path(__file__).parents[2] / "tests" / "infer" / "deeppot_dpa4_graph.pt2"
data_file = Path(__file__).parent / "data_dpa4_graph_pt2.lmp"
data_type_map_file = Path(__file__).parent / "data_type_map_dpa4_graph_pt2.lmp"
data_file_si = Path(__file__).parent / "data_dpa4_graph_pt2.si"
data_file_empty_rank = Path(__file__).parent / "data_dpa4_graph_pt2_empty_rank.lmp"

box = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
coord = np.array(
    [
        [12.83, 2.56, 2.18],
        [12.09, 2.87, 2.74],
        [0.25, 3.32, 1.68],
        [3.36, 3.00, 1.81],
        [3.51, 2.51, 2.60],
        [4.27, 3.22, 1.56],
    ]
)
type_OH = np.array([1, 2, 2, 1, 2, 2])
type_HO = np.array([2, 1, 1, 2, 1, 1])


def setup_module() -> None:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    assert pb_file.is_file(), f"Missing graph archive from gen_dpa4.py: {pb_file}"
    write_water_data_variants(
        box, coord, type_OH, type_HO, data_file, data_type_map_file, data_file_si
    )
    # With three equal x slabs, rank 0 owns every atom and rank 2 receives
    # periodic images. Rank 1 starts at x=30, beyond the 6 angstrom ghost
    # cutoff of every atom and image.
    box_empty_rank = np.array([0, 90, 0, 13, 0, 13, 0, 0, 0])
    write_lmp_data(box_empty_rank, coord, type_OH, data_file_empty_rank)


def teardown_module() -> None:
    remove_test_files(data_file, data_type_map_file, data_file_si, data_file_empty_rank)


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    return read_expected_ref(pb_file.with_suffix(".expected"))["pbc"]


@pytest.fixture
def lammps() -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        yield lmp


@pytest.mark.parametrize(
    ("path", "units", "coeff", "pressure_scale"),
    [
        (data_type_map_file, "metal", "* * H O", None),
        (data_file, "metal", "* *", constants.nktv2p),
        (data_file, "real", "* *", constants.nktv2p_real),
        (data_file_si, "si", "* *", None),
    ],
    ids=["type-map", "metal", "real", "si"],
)
def test_pair_deepmd(
    lammps: Lammps,
    path: Path,
    units: str,
    coeff: str,
    pressure_scale: float | None,
    reference: dict[str, np.ndarray],
) -> None:
    """Check the direct and atomic outputs in metal units for each LAMMPS setup."""
    energy_scale, force_scale = {
        "metal": (1.0, 1.0),
        "real": (constants.ener_metal2real, constants.force_metal2real),
        "si": (constants.ener_metal2si, constants.force_metal2si),
    }[units]
    lammps.commands_list(atomic_lammps_commands(path, units, atom_map="yes"))
    lammps.command(f"pair_style deepmd {pb_file.resolve()}")
    lammps.command(f"pair_coeff {coeff}")
    if pressure_scale is not None:
        lammps.command("compute virial all centroid/stress/atom NULL pair")
    lammps.command("run 0")
    assert lammps.get_thermo("pe") / energy_scale == pytest.approx(
        reference["expected_e"].sum()
    )
    forces = np.array(lammps.gather_atoms("f", 1, 3))
    np.testing.assert_allclose(
        forces / force_scale, reference["expected_f"], rtol=1e-6, atol=1e-12
    )
    if pressure_scale is not None:
        # LAMMPS centroid stress has the opposite sign and a different
        # component order from the row-major DeePMD atomic virial.
        stress = np.array(lammps.gather("c_virial", 1, 9)).reshape(-1, 9)
        order = [0, 4, 8, 3, 6, 7, 1, 2, 5]
        np.testing.assert_allclose(
            -stress / (pressure_scale * energy_scale),
            reference["expected_v"].reshape(-1, 9)[:, order],
            rtol=1e-6,
            atol=1e-12,
        )
    lammps.command("run 1")


def test_pair_deepmd_no_atom_map_fails_fast(lammps: Lammps) -> None:
    """Single-rank periodic images require a mapping to local owners."""
    lammps.commands_list(atomic_lammps_commands(data_file, atom_map="no"))
    lammps.command(f"pair_style deepmd {pb_file.resolve()}")
    lammps.command("pair_coeff * *")
    with pytest.raises(Exception, match="atom_modify map yes"):
        lammps.command("run 0")


@pytest.mark.parametrize(
    "style", ["hybrid/overlay", "hybrid/scaled", "hybrid/scaled/omp"]
)
def test_hybrid_global_pressure(lammps: Lammps, style: str) -> None:
    scaled = style.startswith("hybrid/scaled")
    lammps.commands_list(atomic_lammps_commands(data_file, atom_map="yes"))
    lammps.command("thermo_style custom step pe pxx pyy pzz pxy pxz pyz")

    lammps.command(f"pair_style deepmd {pb_file.resolve()}")
    lammps.command("pair_coeff * *")
    standalone = run_pressure(lammps)
    assert np.linalg.norm(standalone) > 0
    if scaled:
        factor = "0.5"
        if style.endswith("/omp"):
            lammps.command("variable scale equal 0.5")
            factor = "v_scale"
        lammps.command(f"pair_style {style} {factor} deepmd {pb_file.resolve()}")
        lammps.command("pair_coeff * * deepmd")
    else:
        lammps.command(f"pair_style {style} deepmd {pb_file.resolve()} zero 4.0")
        lammps.command("pair_coeff * * deepmd")
        lammps.command("pair_coeff * * zero")
    expected = 0.5 * standalone if scaled else standalone
    np.testing.assert_allclose(run_pressure(lammps), expected, rtol=1e-6, atol=1e-6)


@requires_mpi
def test_pair_deepmd_mpi_dpa4_graph_matches_single_rank() -> None:
    check_graph_mpi(data_file, pb_file)


@requires_mpi
def test_pair_deepmd_mpi_dpa4_graph_empty_rank_does_not_silently_succeed() -> None:
    check_empty_graph_rank(data_file_empty_rank, pb_file)
