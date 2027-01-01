# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check single-model and ensemble DeepMD pair styles on two water molecules."""

import os
import subprocess as sp
import sys
from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import constants
import numpy as np
import pytest
import water_reference as water
from expected_ref import (
    read_expected_ref,
)
from lammps import lammps as Lammps
from lammps_test_utils import (
    CENTROID_COMMANDS,
    CENTROID_ORDER,
    WATER_UNITS,
    atomic_lammps_commands,
    check_water,
    check_water_outputs,
    require_backend,
    requires_mpi,
    run_mpi_model_deviation,
)
from model_convert import (
    ensure_converted_pb,
)

INFER = Path(__file__).parents[2] / "tests" / "infer"
MPI_MODELS = ["tf", "pt", "pt-dpa2", "pt-dpa2-nopbc", "jax"]
MODELS = [*MPI_MODELS, "jax-dpa", "paddle"]

# Mixed ensembles require the TensorFlow graph before any backend-specific
# reference file is opened.
requires_tensorflow = pytest.mark.skipif(
    os.environ.get("ENABLE_TENSORFLOW", "1") != "1",
    reason="The second model requires TensorFlow support.",
)


@dataclass(frozen=True)
class WaterModel:
    path: Path
    reference: dict[str, np.ndarray]
    boundary: str = "p p p"
    atom_map: str | None = None
    centroid_atol: float = 1e-12


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return water.write_inputs(tmp_path_factory.mktemp("water"))


@pytest.fixture(scope="module")
def graph_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("graphs")


def _tf_graph(directory: Path, name: str) -> Path:
    return ensure_converted_pb(INFER / f"{name}.pbtxt", directory / f"{name}.pb")


@pytest.fixture(scope="module")
def model(request: pytest.FixtureRequest, graph_dir: Path) -> WaterModel:
    """Load only the selected backend's model and reference data."""
    name = request.param
    if name == "tf":
        require_backend("ENABLE_TENSORFLOW", "TensorFlow")
        return WaterModel(_tf_graph(graph_dir, "deeppot"), water.DEEPPOT)
    if name == "paddle":
        require_backend("ENABLE_PADDLE", "Paddle")
        return WaterModel(INFER / "deeppot_sea.json", water.SEA, centroid_atol=1e-7)
    if name in ("jax", "jax-dpa"):
        require_backend("ENABLE_JAX", "JAX")
        if name == "jax-dpa":
            return WaterModel(
                INFER / "deeppot_dpa.savedmodel", water.DPA_JAX, atom_map="yes"
            )
        return WaterModel(INFER / "deeppot_sea.savedmodel", water.SEA)

    require_backend("ENABLE_PYTORCH", "PyTorch")
    if name == "pt":
        return WaterModel(INFER / "deeppot_sea.pth", water.SEA)
    path = INFER / "deeppot_dpa2.pth"
    ref = read_expected_ref(path.with_suffix(".expected"))
    if name == "pt-dpa2-nopbc":
        return WaterModel(path, ref["nopbc"], boundary="f f f")
    return WaterModel(path, ref["pbc"])


@pytest.fixture(scope="module")
def second_model(model: WaterModel, graph_dir: Path) -> WaterModel:
    if model.boundary == "f f f":
        return WaterModel(
            _tf_graph(graph_dir, "deeppot"), water.DEEPPOT_NOPBC, boundary="f f f"
        )
    return WaterModel(_tf_graph(graph_dir, "deeppot-1"), water.DEEPPOT_1)


@pytest.fixture
def lmp(model: WaterModel, data: dict[str, Path], units: str) -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(
            atomic_lammps_commands(
                data[units], units, boundary=model.boundary, atom_map=model.atom_map
            )
        )
        yield instance


def _check_centroid(lmp: Lammps, model: WaterModel, units: str, *, atol: float) -> None:
    """Check atomic virials and the TensorFlow pair-energy and pressure computes."""
    lmp.commands_list(CENTROID_COMMANDS)
    pressure = model.path.suffix == ".pb" and units == "metal"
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
    check_water_outputs(
        lmp,
        model.reference,
        units,
        centroid=True,
        atol=atol,
        virial_atol=model.centroid_atol,
    )
    if pressure:
        energy = np.array(lmp.gather("c_eatom", 1, 1))
        assert energy == pytest.approx(model.reference["expected_e"])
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
    *,
    atol: float = 1e-12,
) -> None:
    """Compute deviations independently from both models' atomic references."""
    energy_scale, force_scale, _ = WATER_UNITS[units]
    forces = np.stack(
        [m.reference["expected_f"].reshape(-1, 3) for m in (model, second)]
    )
    virials = np.stack(
        [m.reference["expected_v"].reshape(-1, 9) for m in (model, second)]
    )
    natoms = forces.shape[1]
    totals = virials.sum(axis=1)
    std_f = np.linalg.norm(forces.std(axis=0), axis=1)
    std_v = totals.std(axis=0) / natoms
    if mode == "relative":
        std_f /= np.linalg.norm(forces.mean(axis=0), axis=1) + 1.0
    elif mode == "relative_v":
        std_v /= np.abs(totals.mean(axis=0)) / natoms + 1.0

    # The pair style scales the output columns even for relative deviations.
    md = np.loadtxt(output)
    virial_stats = np.array([std_v.max(), std_v.min(), np.sqrt(np.mean(std_v**2))])
    force_stats = np.array([std_f.max(), std_f.min(), std_f.mean()])
    assert md[1:4] == pytest.approx(virial_stats * energy_scale, rel=1e-6, abs=atol)
    assert md[4:7] == pytest.approx(force_stats * force_scale, rel=1e-6, abs=atol)
    assert md[7:] == pytest.approx(std_f * force_scale, rel=1e-6, abs=atol)


@pytest.mark.parametrize("model", MODELS, indirect=True)
@pytest.mark.parametrize(("system", "units", "coeff"), water.SINGLE_CASES)
def test_pair_deepmd(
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
        centroid=False,
    )


@pytest.mark.parametrize("model", MODELS, indirect=True)
@pytest.mark.parametrize("units", ["metal", "real"])
def test_pair_deepmd_virial(model: WaterModel, lmp: Lammps, units: str) -> None:
    lmp.command(f"pair_style deepmd {model.path}")
    lmp.command("pair_coeff * *")
    # In metal units only Paddle's atomic virial needs its centroid tolerance.
    atol = model.centroid_atol if units == "real" else 1e-12
    _check_centroid(lmp, model, units, atol=atol)


@requires_tensorflow
@pytest.mark.parametrize("model", MODELS, indirect=True)
@pytest.mark.parametrize("units", ["metal", "real"])
@pytest.mark.parametrize("mode", ["absolute", "centroid", "relative", "relative_v"])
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
        atol = model.centroid_atol
        _check_centroid(lmp, model, units, atol=atol)
    else:
        atol = 1e-12
        lmp.command("run 0")
        check_water_outputs(lmp, model.reference, units, centroid=False)
    _check_deviation(output, model, second_model, units, mode, atol=atol)


@pytest.mark.parametrize(
    ("model", "advance"), [("tf", False), ("pt-dpa2", True)], indirect=["model"]
)
def test_pair_deepmd_type_map_with_null(
    model: WaterModel, data: dict[str, Path], advance: bool
) -> None:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data["type-map"]))
        lmp.command(
            f"pair_style hybrid/scaled 0.5 deepmd {model.path} 0.5 deepmd {model.path}"
        )
        lmp.command("pair_coeff * * deepmd 1 H NULL")
        lmp.command("pair_coeff * * deepmd 2 NULL O")
        lmp.command("run 0")
        if advance:
            lmp.command("run 1")


@pytest.mark.parametrize("model", ["tf"], indirect=True)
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


@requires_mpi
@requires_tensorflow
@pytest.mark.parametrize("model", MPI_MODELS, indirect=True)
@pytest.mark.parametrize("balance", [True, False], ids=["balanced", "empty-rank"])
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
        Path(__file__).with_name("run_mpi_pair_deepmd.py"),
        data["metal"],
        model.path,
        second_model.path,
        output,
        extra_args=extra_args,
    )
    assert pe == pytest.approx(model.reference["expected_e"].sum())
    _check_deviation(output, model, second_model, "metal", "relative")


@requires_mpi
@pytest.mark.parametrize("model", ["tf"], indirect=True)
def test_pair_deepmd_mpi_subcommunicators(
    model: WaterModel, second_model: WaterModel, data: dict[str, Path], tmp_path: Path
) -> None:
    """Independent LAMMPS communicators must load their requested models."""
    output_a = tmp_path / "forces_a.out"
    output_b = tmp_path / "forces_b.out"
    sp.check_call(
        [
            "mpirun",
            "-n",
            "4",
            sys.executable,
            str(Path(__file__).with_name("run_mpi_pair_subcommunicators.py")),
            str(data["metal"]),
            str(model.path),
            str(second_model.path),
            str(output_a),
            str(output_b),
        ],
        timeout=120,
    )
    np.testing.assert_allclose(np.loadtxt(output_a), model.reference["expected_f"])
    np.testing.assert_allclose(
        np.loadtxt(output_b), second_model.reference["expected_f"]
    )
