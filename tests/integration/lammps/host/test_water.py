# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check single-model and ensemble DeepMD pair styles on two water molecules."""

from collections.abc import (
    Callable,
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

from tests.cases.data import (
    water,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.launch import (
    run_mpi,
    run_mpi_model_deviation,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_COMMANDS,
    CENTROID_ORDER,
    Lammps,
    atomic_lammps_commands,
    check_water,
    check_water_outputs,
    deviation_option,
    deviation_row,
    read_deviation,
)
from tests.integration.lammps.fixtures.systems import (
    write_water,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)


@dataclass(frozen=True)
class WaterModel:
    path: Path
    reference: dict[str, np.ndarray]
    boundary: str = "p p p"
    atom_map: str | None = None
    extra_type: bool = False

    @property
    def coefficients(self) -> str:
        return "pair_coeff * * O H NULL" if self.extra_type else "pair_coeff * *"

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
    forces = np.stack(
        [m.reference["expected_f"].reshape(-1, 3) for m in (model, second)]
    )
    virials = np.stack(
        [m.reference["expected_v"].reshape(-1, 9) for m in (model, second)]
    )
    actual = read_deviation(output, units, mode)
    if model.extra_type:
        # The NULL atom has a row in the report but no force or virial share.
        assert np.isnan(actual[-1])
        actual = actual[:-1]
        forces = forces[:, :-1]
    expected = deviation_row(forces, virials.sum(axis=1), mode=mode)
    assert actual == pytest.approx(expected, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize(
    ("model", "system", "units", "coeff"),
    [
        ("sea", "metal", "metal", "* *"),
        ("sea", "real", "real", "* *"),
        ("sea", "si", "si", "* *"),
        ("sea-extra-type", "type-map", "metal", "* * H O NULL"),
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
        check_water_outputs(lmp, _model("sea").reference, "real", centroid=True)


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
    lmp.command(model.coefficients)
    _check_centroid(lmp, model, units)


@pytest.mark.parametrize(
    ("model", "units", "mode", "centroid"),
    [
        ("sea", "metal", "absolute", False),
        ("sea", "real", "relative", False),
        ("sea-extra-type", "metal", "absolute", True),
        ("sea-extra-type", "real", "relative_v", False),
        ("dpa2", "metal", "relative_v", False),
        ("dpa2", "real", "absolute", True),
        ("dpa2-nopbc", "metal", "relative", False),
        ("dpa2-nopbc", "real", "absolute", False),
    ],
    indirect=["model"],
)
def test_pair_deepmd_model_devi(
    model: WaterModel,
    second_model: WaterModel,
    lmp: Lammps,
    units: str,
    mode: str,
    centroid: bool,
    tmp_path: Path,
) -> None:
    output = tmp_path / "md.out"
    options = deviation_option(units, mode)

    lmp.command(
        f"pair_style deepmd {model.path} {second_model.path} "
        f"out_file {output} out_freq 1 atomic {options}"
    )
    lmp.command(model.coefficients)
    if centroid:
        _check_centroid(lmp, model, units)
    else:
        lmp.command("run 0")
        check_water_outputs(lmp, model.reference, units, centroid=False)
    _check_deviation(output, model, second_model, units, mode)


@pytest.mark.parametrize("model", ["sea", "dpa2"], indirect=True)
def test_pair_deepmd_type_map_with_null(
    model: WaterModel,
    data: dict[str, Path],
    reference_eval: Callable[..., dict[str, np.ndarray]],
) -> None:
    """Each scaled substyle evaluates only the atoms mapped to its element."""
    coord, types, box = water.water_inputs()
    energy = 0.0
    forces = np.empty_like(coord[0])
    for element in (0, 1):
        selected = types[0] == element
        values = reference_eval(model.path, coord[:, selected], box, types[0, selected])
        energy += 0.5 * values["energy"].item()
        forces[selected] = 0.5 * values["force"][0]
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
        assert lmp.get_thermo("pe") == pytest.approx(energy, rel=1e-8, abs=1e-8)
        np.testing.assert_allclose(
            lmp.gather_atoms("f", 1, 3), forces.ravel(), rtol=1e-6, atol=1e-8
        )
        lmp.command("run 1")


@pytest.mark.parametrize("model", ["sea"], indirect=True)
def test_pair_deepmd_model_devi_atomic_reinit_clear(
    model: WaterModel, second_model: WaterModel, data: dict[str, Path], tmp_path: Path
) -> None:
    """Restart appends ID-ordered rows, while a fresh run replaces the file."""
    output = tmp_path / "md.out"
    restart = tmp_path / "water.restart"
    setup = atomic_lammps_commands(data["metal"])
    sample = [
        f"pair_style deepmd {model.path} {second_model.path} "
        f"out_file {output} out_freq 1 atomic",
        "pair_coeff * *",
        "run 0",
    ]
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            [*setup, *sample, "run 0", f"write_restart {restart}", "clear"]
        )
        before = output.read_text().splitlines()
        assert len(before) == 3 and before[0].startswith("#")
        assert before[1] == before[2]
        lmp.commands_list([f"read_restart {restart}", *sample, "clear"])
        assert output.read_text().splitlines() == [*before, before[1]]
        lmp.commands_list([*setup, *sample])
    assert output.read_text().splitlines() == before[:2]
    _check_deviation(output, model, second_model, "metal", "absolute")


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
    fields = run_mpi_model_deviation(
        data["metal"],
        model.path,
        second_model.path,
        output,
        partition="balanced" if balance else "unowned",
        boundary=model.boundary,
    )
    assert fields["pe"] == pytest.approx(model.reference["expected_e"].sum())
    assert fields["forces"] == pytest.approx(
        model.reference["expected_f"].reshape(-1, 3)
    )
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
        "subcommunicators",
        4,
        data["metal"],
        model.path,
        second_model.path,
        output_a,
        output_b,
        timeout=120,
    )
    np.testing.assert_allclose(
        np.loadtxt(output_a), model.reference["expected_f"].reshape(-1, 3)
    )
    np.testing.assert_allclose(
        np.loadtxt(output_b), second_model.reference["expected_f"].reshape(-1, 3)
    )


@pytest.mark.parametrize("frequency", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_ensemble_cutoff(tmp_path: Path, reverse: bool, frequency: int) -> None:
    """An O-H pair beyond 4 Å only acts through the longer-range member."""
    from deepmd.deploy.package import (
        inspect,
    )

    short = MODEL_DIR / "deeppot_dpa4_graph.pt2"
    long = MODEL_DIR / "deeppot_sea.pt2"
    assert (inspect(short).cutoff, inspect(long).cutoff) == (4.0, 6.0)

    def evaluate(*models: Path) -> np.ndarray:
        options = ""
        if len(models) > 1:
            options = f" out_file {tmp_path / 'ensemble.out'} out_freq {frequency}"
        with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
            lmp.commands_list(
                [
                    "units metal",
                    "atom_style atomic",
                    "atom_modify map yes",
                    "region cell block 0 24 0 24 0 24 units box",
                    "create_box 2 cell",
                    "create_atoms 1 single 8 8 8 units box",
                    "create_atoms 2 single 12.5 8 8 units box",
                    "mass 1 16",
                    "mass 2 2",
                    "neighbor 0.1 bin",
                    f"pair_style deepmd {' '.join(map(str, models))}{options}",
                    "pair_coeff * * O H",
                    "run 0",
                ]
            )
            # The driver's force alone cannot reveal an oversized list when
            # reporting is disabled. The full list includes both directions.
            neighbors = lmp.get_neighlist(lmp.find_pair_neighlist("deepmd"))
            assert neighbors is not None
            active = models if frequency else models[:1]
            expected = 1 if long in active else 0
            assert [count for _, count, _ in neighbors] == [expected, expected]
            return np.array(lmp.gather_atoms("f", 1, 3)).reshape(2, 3)

    models = (long, short) if reverse else (short, long)
    first, second = map(evaluate, models)
    assert np.linalg.norm(first - second) > 1e-10
    np.testing.assert_allclose(evaluate(*models), first, atol=1e-12, rtol=1e-10)
    report = tmp_path / "ensemble.out"
    if frequency:
        row = read_deviation(report, "metal", "absolute")
        assert row[1] == pytest.approx(
            np.linalg.norm(first - second, axis=1).max() / 2, rel=1e-6, abs=1e-12
        )
    else:
        assert not report.exists() or not any(
            line.strip() and not line.startswith("#")
            for line in report.read_text().splitlines()
        )
