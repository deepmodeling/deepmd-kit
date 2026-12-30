# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-rank and MPI checks for native-spin DPA4 LAMMPS archives."""

from pathlib import (
    Path,
)

import constants
import numpy as np
import pytest
from lammps import lammps as Lammps
from lammps_test_utils import (
    run_mpi_pair_runner,
)

HBAR_METAL = 6.5821191e-04
_VIRIAL_ORDER = [0, 4, 8, 3, 6, 7, 1, 2, 5]


def spin_commands(
    data_file: Path, model: Path, pair_style: str, options: str = ""
) -> list[str]:
    """Set up the NiO system with an atom map for ghost ownership."""
    return [
        "units metal",
        "boundary p p p",
        "atom_style spin",
        "atom_modify map yes",
        "neighbor 2.0 bin",
        "neigh_modify every 10 delay 0 check no",
        f"read_data {data_file.resolve()}",
        "mass 1 58",
        "mass 2 16",
        "timestep 0.0005",
        "fix 1 all nve",
        f"pair_style {pair_style} {model.resolve()} {options}".rstrip(),
        "pair_coeff * *",
        "compute fmprop all property/atom fmx fmy fmz",
    ]


def check_mpi(data_file: Path, model: Path, pair_style: str, nprocs: int) -> None:
    """Check owner forces and magnetic forces after domain decomposition."""
    runner = Path(__file__).with_name("run_mpi_pair_deepmd_spin_graph_dpa4_pt2.py")
    single, multi = [
        run_mpi_pair_runner(
            runner,
            data_file,
            model,
            nprocs=ranks,
            processors=f"{ranks} 1 1",
            extra_args=["--pair-style", pair_style],
            output_columns=(("forces", 3), ("magnetic", 3)),
            timeout=120,
        )
        for ranks in (1, nprocs)
    ]
    for key in ("pe", "forces", "magnetic"):
        if key != "pe":
            assert np.abs(multi[key]).max() > 1e-6
        np.testing.assert_allclose(
            multi[key], single[key], rtol=1e-10, atol=1e-10, err_msg=key
        )


def check_single_rank(
    data_file: Path, model: Path, reference: dict[str, np.ndarray]
) -> None:
    """Compare all pair outputs on the same initial four-atom configuration."""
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
        expected = reference["fm"].reshape(-1, 3) * (spin_norm / HBAR_METAL)[:, None]
        np.testing.assert_allclose(magnetic, expected, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(magnetic[reference["atype"] == 1], 0)
        np.testing.assert_allclose(
            lmp.gather("c_eatom", 1, 1), reference["ae"], atol=1e-8, rtol=1e-8
        )

        # LAMMPS reports centroid stresses in pressure units times volume.
        virial = reference["av"].reshape(-1, 9)[:, _VIRIAL_ORDER]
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
