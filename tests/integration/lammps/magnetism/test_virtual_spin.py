# SPDX-License-Identifier: LGPL-3.0-or-later
"""LAMMPS virtual-spin forces and deviations for periodic and isolated NiO."""

from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data import (
    water,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.launch import (
    run_mpi_model_deviation,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_ORDER,
    Lammps,
    deviation_row,
    gather,
    spin_tallies,
)
from tests.integration.lammps.fixtures.systems import (
    NIO_COORD,
    NIO_SPIN,
    NIO_TYPES,
    write_lmp_data,
)
from tests.integration.lammps.fixtures.virtual_spin_reference import (
    CLUSTER,
    PERIODIC,
    SpinReference,
)

MODEL = MODEL_DIR / "deeppot_dpa_spin.pt2"
SECOND_MODEL = MODEL_DIR / "deeppot_dpa_spin_md1.pt2"


@pytest.fixture
def data_file(reference: SpinReference, tmp_path: Path) -> Path:
    data = tmp_path / "nio.lmp"
    width = 13 if reference is PERIODIC else 100
    box = np.array([0, width, 0, width, 0, width, 0, 0, 0])
    write_lmp_data(box, NIO_COORD, NIO_TYPES, data, spin=NIO_SPIN)
    return data


@pytest.fixture
def lmp(reference: SpinReference, data_file: Path) -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(
            [
                "units metal",
                f"boundary {reference.boundary}",
                "atom_style spin",
                "neighbor 2.0 bin",
                "neigh_modify every 10 delay 0 check no",
                f"read_data {data_file}",
                "mass 1 58",
                "mass 2 16",
                "timestep 0.0005",
                "fix 1 all nve",
                "compute fmprop all property/atom fmx fmy fmz",
            ]
        )
        yield instance


def _precession(reference: SpinReference) -> np.ndarray:
    """Convert the driving model's magnetic force to frequency in inverse ps."""
    magnitude = np.linalg.norm(NIO_SPIN, axis=1, keepdims=True)
    return reference.magnetic[0] * magnitude / constants.HBAR_METAL


def _check_driving_model(lmp: Lammps, reference: SpinReference) -> None:
    assert lmp.get_thermo("pe") == pytest.approx(reference.energy)
    forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
    assert forces == pytest.approx(reference.forces[0])
    assert gather(lmp, "c_fmprop", 3) == pytest.approx(_precession(reference))


@pytest.mark.parametrize("reference", [PERIODIC, CLUSTER], ids=["pbc", "nopbc"])
def test_pair_deepmd(lmp: Lammps, reference: SpinReference) -> None:
    lmp.commands_list([f"pair_style deepspin {MODEL}", "pair_coeff * *", "run 0"])
    _check_driving_model(lmp, reference)
    lmp.command("run 1")


@pytest.mark.parametrize("reference", [PERIODIC], ids=["pbc"])
def test_pair_deepmd_virial(lmp: Lammps, reference: SpinReference) -> None:
    lmp.commands_list([f"pair_style deepspin {MODEL}", "pair_coeff * *"])
    energy, pressure, atomic = spin_tallies(lmp)
    _check_driving_model(lmp, reference)
    assert energy == pytest.approx(reference.atomic_energy)
    assert reference.atomic_virial is not None
    virial = reference.atomic_virial[:, CENTROID_ORDER]
    assert pressure == pytest.approx(virial[:, :6].sum(axis=0) / lmp.get_thermo("vol"))
    assert atomic == pytest.approx(virial)


@pytest.mark.parametrize("reference", [PERIODIC], ids=["pbc"])
def test_virtual_ensemble_rejects_native_member(lmp: Lammps) -> None:
    """An ensemble cannot reinterpret a native moment as a virtual displacement."""
    other = MODEL_DIR / "deeppot_dpa4_spin_graph.pt2"
    with pytest.raises(Exception, match="incompatible spin scheme"):
        lmp.commands_list(
            [
                f"pair_style deepspin {MODEL} {other} out_freq 1",
                "pair_coeff * * Ni O",
                "run 0",
            ]
        )


def _check_deviation(output: Path, reference: SpinReference, mode: str) -> None:
    expected = deviation_row(
        reference.forces,
        reference.virials,
        # Only nickel has a defined magnetic force. Oxygen still contributes
        # to the spatial and virial statistics.
        magnetic=reference.magnetic[:, NIO_TYPES == 1],
        mode=mode,
        atomic=mode != "absolute",
    )
    assert np.loadtxt(output)[1:] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("reference", "mode"),
    [
        pytest.param(PERIODIC, "absolute", id="periodic-absolute"),
        pytest.param(PERIODIC, "relative", id="periodic-relative"),
        pytest.param(CLUSTER, "relative_v", id="cluster-relative-virial"),
    ],
)
def test_pair_deepmd_model_devi(
    lmp: Lammps, reference: SpinReference, tmp_path: Path, mode: str
) -> None:
    output = tmp_path / "md.out"
    options = "" if mode == "absolute" else f"atomic {mode} 1.0"
    if mode == "relative":
        options += " relative_mag 1.0"
    lmp.commands_list(
        [
            f"pair_style deepspin {MODEL} {SECOND_MODEL} out_file {output} "
            f"out_freq 1 {options}",
            "pair_coeff * *",
            "run 0",
        ]
    )
    _check_driving_model(lmp, reference)
    _check_deviation(output, reference, mode)


@pytest.mark.mpi
@pytest.mark.parametrize(
    ("reference", "partition"),
    [(PERIODIC, "balanced"), (PERIODIC, "ghosts"), (CLUSTER, "empty")],
    ids=["periodic", "ghosts-only", "empty"],
)
def test_pair_deepmd_mpi(
    reference: SpinReference, data_file: Path, tmp_path: Path, partition: str
) -> None:
    output = tmp_path / "md.out"
    fields = run_mpi_model_deviation(
        data_file,
        MODEL,
        SECOND_MODEL,
        output,
        partition=partition,
        boundary=reference.boundary,
        spin=True,
    )
    assert fields["pe"] == pytest.approx(reference.energy)
    assert fields["forces"] == pytest.approx(reference.forces[0])
    assert fields["force_mag"] == pytest.approx(_precession(reference))
    _check_deviation(output, reference, "relative")


@pytest.mark.parametrize(
    ("units", "length", "frequency"),
    [("metal", 1.0, 1.0), ("real", 1.0, 1e-3), ("si", constants.dist_metal2si, 1e12)],
)
def test_precession_units(
    tmp_path: Path, units: str, length: float, frequency: float
) -> None:
    """SPIN stores an inverse time. One ps equals 1,000 fs or 1e-12 s."""
    data = tmp_path / "nio.lmp"
    write_lmp_data(
        water.BOX * length, NIO_COORD * length, NIO_TYPES, data, spin=NIO_SPIN
    )
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            [
                f"units {units}",
                "atom_style spin",
                "atom_modify map yes",
                f"read_data {data}",
                "mass * 12",
                f"neighbor {2 * length} bin",
                f"pair_style deepspin {MODEL}",
                "pair_coeff * *",
                "compute fmprop all property/atom fmx fmy fmz",
                "run 0",
            ]
        )
        precession = gather(lmp, "c_fmprop", 3)
    np.testing.assert_allclose(
        precession / frequency, _precession(PERIODIC), rtol=1e-10, atol=1e-9
    )
