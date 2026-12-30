# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check single-model and ensemble DeepMD pair styles on two water molecules."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases import (
    water,
)
from . import (
    constants,
)
from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .mpi import (
    run_mpi,
    run_mpi_model_deviation,
)
from .pair import (
    CENTROID_COMMANDS,
    CENTROID_ORDER,
    WATER_UNITS,
    Lammps,
    atomic_lammps_commands,
    check_water,
    check_water_outputs,
    deviation_row,
)
from .systems import (
    write_water,
)


@dataclass(frozen=True)
class WaterModel:
    path: Path
    reference: dict[str, np.ndarray]
    boundary: str = "p p p"
    atom_map: str | None = None
    extra_type: bool = False

    @property
    def masses(self) -> tuple[float, ...]:
        return (16, 2, 16) if self.extra_type else (16, 2)


@pytest.fixture(scope="module")
def data(
    model: WaterModel, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    return write_water(tmp_path_factory.mktemp("water"), extra_type=model.extra_type)


def _model(name: str, *, periodic: bool = True, extra_type: bool = False) -> WaterModel:
    path = MODEL_DIR / f"deeppot_{name}.pt2"
    if name == "sea":
        reference = water.SEA
    else:
        section = "pbc" if periodic else "nopbc"
        reference = read_expected_ref(path.with_suffix(".expected"))[section]
    if extra_type:
        reference = {
            key: np.pad(values.reshape(6, -1), ((0, 1), (0, 0)))
            for key, values in reference.items()
        }
    return WaterModel(
        path,
        reference,
        boundary="p p p" if periodic else "f f f",
        atom_map="yes" if name == "dpa2" else None,
        extra_type=extra_type,
    )


@pytest.fixture(scope="module")
def model(request: pytest.FixtureRequest) -> WaterModel:
    name = request.param
    return _model(
        name.split("-")[0],
        periodic=name != "dpa2-nopbc",
        extra_type=name == "sea-extra-type",
    )


@pytest.fixture(scope="module")
def second_model(model: WaterModel) -> WaterModel:
    return _model(
        "dpa1", periodic=model.boundary == "p p p", extra_type=model.extra_type
    )


@pytest.fixture
def lmp(model: WaterModel, data: dict[str, Path], units: str) -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(
            atomic_lammps_commands(
                data[units],
                units,
                boundary=model.boundary,
                atom_map=model.atom_map,
                masses=model.masses,
            )
        )
        yield instance


def _check_centroid(lmp: Lammps, model: WaterModel, units: str) -> None:
    """Check atomic virials, pair energies and pressure."""
    lmp.commands_list(CENTROID_COMMANDS)
    pressure = units == "metal"
    if pressure:
        lmp.commands_list(
            [
                "compute eatom all pe/atom pair",
                "compute etotal all reduce sum c_eatom",
                "compute p all pressure NULL pair",
                "thermo_style custom step pe c_total c_etotal c_p[1]",
            ]
        )
    lmp.command("run 0")
    check_water_outputs(lmp, model.reference, units, centroid=True)
    if pressure:
        energy = np.array(lmp.gather("c_eatom", 1, 1))
        assert energy == pytest.approx(model.reference["expected_e"].reshape(-1))
        tensor = lmp.numpy.extract_compute("p", 0, 1)[:6]
        virial = model.reference["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER[:6]]
        volume = np.prod(water.BOX[[1, 3, 5]])
        assert tensor / constants.nktv2p == pytest.approx(virial.sum(axis=0) / volume)


def _check_deviation(
    output: Path,
    model: WaterModel,
    second: WaterModel,
    units: str,
    mode: str,
) -> None:
    """Compute deviations independently from both models' atomic references."""
    energy_scale, force_scale, _ = WATER_UNITS[units]
    forces = np.stack(
        [m.reference["expected_f"].reshape(-1, 3) for m in (model, second)]
    )
    virials = np.stack(
        [m.reference["expected_v"].reshape(-1, 9) for m in (model, second)]
    )
    expected = deviation_row(forces, virials.sum(axis=1), mode=mode)
    # LAMMPS scales even relative deviations in the selected unit system.
    expected[:3] *= energy_scale
    expected[3:] *= force_scale
    assert np.loadtxt(output)[1:] == pytest.approx(expected, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize(
    ("model", "system", "units", "coeff"),
    [
        ("sea", "metal", "metal", "* *"),
        ("sea", "real", "real", "* *"),
        ("sea", "si", "si", "* *"),
        ("sea-extra-type", "type-map", "metal", "* * H O"),
        ("dpa2", "type-map", "metal", "* * H O"),
        ("dpa2-nopbc", "metal", "metal", "* *"),
    ],
    indirect=["model"],
)
def test_units_and_types(
    model: WaterModel, data: dict[str, Path], system: str, units: str, coeff: str
) -> None:
    check_water(
        data[system],
        model.path,
        model.reference,
        units=units,
        coeff=coeff,
        boundary=model.boundary,
        atom_map=model.atom_map,
        masses=model.masses,
        centroid=False,
    )


def test_units_changed_after_pair_style(water_data: dict[str, Path]) -> None:
    """Units can change until box creation. All pair outputs use the active units."""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.command("units metal")
        lmp.command(f"pair_style deepmd {MODEL_DIR / 'deeppot_sea.pt2'}")
        lmp.commands_list(atomic_lammps_commands(water_data["real"], "real"))
        lmp.command("pair_coeff * *")
        lmp.commands_list(CENTROID_COMMANDS)
        lmp.command("run 0")
        check_water_outputs(lmp, water.SEA, "real", centroid=True)


@pytest.mark.parametrize(
    ("model", "units"),
    [
        ("sea", "metal"),
        ("sea-extra-type", "real"),
        ("dpa2", "metal"),
        ("dpa2-nopbc", "real"),
    ],
    indirect=["model"],
)
def test_atomic_pressure(model: WaterModel, lmp: Lammps, units: str) -> None:
    lmp.command(f"pair_style deepmd {model.path}")
    lmp.command("pair_coeff * *")
    _check_centroid(lmp, model, units)


@pytest.mark.parametrize(
    ("model", "units", "mode"),
    [
        ("sea", "metal", "absolute"),
        ("sea", "real", "relative"),
        ("sea-extra-type", "metal", "centroid"),
        ("sea-extra-type", "real", "relative_v"),
        ("dpa2", "metal", "relative_v"),
        ("dpa2", "real", "centroid"),
        ("dpa2-nopbc", "metal", "relative"),
        ("dpa2-nopbc", "real", "absolute"),
    ],
    indirect=["model"],
)
def test_pair_deepmd_model_devi(
    model: WaterModel,
    second_model: WaterModel,
    lmp: Lammps,
    units: str,
    mode: str,
    tmp_path: Path,
) -> None:
    output = tmp_path / "md.out"
    energy_scale, force_scale, _ = WATER_UNITS[units]
    options = ""
    if mode == "relative":
        options = f"relative {force_scale}"
    elif mode == "relative_v":
        options = f"relative_v {energy_scale}"

    lmp.command(
        f"pair_style deepmd {model.path} {second_model.path} "
        f"out_file {output} out_freq 1 atomic {options}"
    )
    lmp.command("pair_coeff * *")
    if mode == "centroid":
        _check_centroid(lmp, model, units)
    else:
        lmp.command("run 0")
        check_water_outputs(lmp, model.reference, units, centroid=False)
    _check_deviation(output, model, second_model, units, mode)


@pytest.mark.parametrize("model", ["sea", "dpa2"], indirect=True)
def test_pair_deepmd_type_map_with_null(
    model: WaterModel, data: dict[str, Path]
) -> None:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            atomic_lammps_commands(data["type-map"], atom_map=model.atom_map)
        )
        lmp.command(
            f"pair_style hybrid/scaled 0.5 deepmd {model.path} 0.5 deepmd {model.path}"
        )
        lmp.command("pair_coeff * * deepmd 1 H NULL")
        lmp.command("pair_coeff * * deepmd 2 NULL O")
        lmp.command("run 0")
        lmp.command("run 1")


@pytest.mark.parametrize("model", ["sea"], indirect=True)
def test_pair_deepmd_model_devi_atomic_reinit_clear(
    model: WaterModel, second_model: WaterModel, data: dict[str, Path], tmp_path: Path
) -> None:
    """Re-enter init_style on one pair before releasing its atomic buffers."""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data["metal"]))
        lmp.command(
            f"pair_style deepmd {model.path} {second_model.path} "
            f"out_file {tmp_path / 'md.out'} out_freq 1 atomic"
        )
        lmp.command("pair_coeff * *")
        lmp.command("run 0")
        lmp.command("run 0")
        lmp.command("clear")


@pytest.mark.mpi
@pytest.mark.parametrize(
    ("model", "balance"),
    [("sea", True), ("sea", False), ("dpa2", True), ("dpa2-nopbc", False)],
    indirect=["model"],
)
def test_pair_deepmd_mpi(
    model: WaterModel,
    second_model: WaterModel,
    data: dict[str, Path],
    balance: bool,
    tmp_path: Path,
) -> None:
    output = tmp_path / "md.out"
    extra_args = ["--balance"] if balance else []
    if model.boundary == "f f f":
        extra_args.append("--nopbc")
    pe = run_mpi_model_deviation(
        data["metal"],
        model.path,
        second_model.path,
        output,
        extra_args=extra_args,
    )
    assert pe == pytest.approx(model.reference["expected_e"].sum())
    _check_deviation(output, model, second_model, "metal", "relative")


@pytest.mark.mpi
@pytest.mark.parametrize("model", ["sea"], indirect=True)
def test_pair_deepmd_mpi_subcommunicators(
    model: WaterModel, second_model: WaterModel, data: dict[str, Path], tmp_path: Path
) -> None:
    """Independent LAMMPS communicators must load their requested models."""
    output_a = tmp_path / "forces_a.out"
    output_b = tmp_path / "forces_b.out"
    run_mpi(
        "run_mpi_pair_subcommunicators.py",
        4,
        data["metal"],
        model.path,
        second_model.path,
        output_a,
        output_b,
        timeout=120,
    )
    np.testing.assert_allclose(np.loadtxt(output_a), model.reference["expected_f"])
    np.testing.assert_allclose(
        np.loadtxt(output_b), second_model.reference["expected_f"].reshape(-1, 3)
    )
