# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame and atom parameters for LAMMPS .pt2 models."""

import subprocess
from collections.abc import (
    Callable,
    Iterator,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases import (
    water,
)
from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .pair import (
    CENTROID_COMMANDS,
    Lammps,
    atomic_lammps_commands,
    check_water_outputs,
)
from .systems import (
    write_lmp_data,
)

pt2_file = MODEL_DIR / "fparam_aparam_default.pt2"
pt2_file_no_default = MODEL_DIR / "fparam_aparam.pt2"

# gen_fparam_aparam checks the atomic reference against inference_reference.yaml.
type_all = np.ones(len(water.COORD), dtype=int)


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    data_file = tmp_path / "data.lmp"
    write_lmp_data(water.BOX, water.COORD, type_all, data_file)
    return data_file


@pytest.fixture
def lmp(data_file: Path) -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(atomic_lammps_commands(data_file, masses=(16,)))
        yield instance


@pytest.mark.parametrize(
    ("model", "frame"),
    [
        (pt2_file, ""),
        (pt2_file, "fparam 0.25852028"),
        (pt2_file_no_default, "fparam 0.25852028"),
    ],
)
def test_pair_deepmd_fparam_aparam(lmp: Lammps, model: Path, frame: str) -> None:
    """Explicit and default frame parameters yield the same energy and forces."""
    ref = read_expected_ref(pt2_file.with_suffix(".expected"))["default"]
    lmp.command(f"pair_style deepmd {model.resolve()} {frame} aparam 0.25852028")
    lmp.command("pair_coeff * *")
    lmp.commands_list(CENTROID_COMMANDS)
    lmp.command("run 0")
    check_water_outputs(lmp, ref, "metal", centroid=True)
    lmp.command("run 1")


@pytest.mark.parametrize(
    ("model", "frame"), [(pt2_file, ""), (pt2_file_no_default, "fparam 0.1")]
)
def test_ttm_periodic_cell(
    lmp: Lammps, tmp_path: Path, model: Path, frame: str
) -> None:
    """An atom just below xlo samples the last x cell of a noncubic grid."""
    if not lmp.has_style("fix", "ttm"):
        pytest.skip("LAMMPS was built without fix ttm")
    temperatures = tmp_path / "grid.dat"
    temperatures.write_text("1 1 1 0.25\n2 1 1 0.5\n3 1 1 1.0\n")
    pair = f"pair_style deepmd {model.resolve()} {frame}"
    # Atom 3 moves from x = 0.25 to -0.05 before the next neighbor rebuild.
    lmp.commands_list(
        [
            "change_box all ortho",
            "unfix 1",
            "group moving id 3",
            "fix drift moving move linear -600 0 0 units box",
            f"fix grid moving ttm 12345 1 1 1 0.01 0 0 3 1 1 infile {temperatures}",
            f"{pair} ttm grid",
            "pair_coeff * *",
            "run 1",
        ]
    )
    energy = lmp.get_thermo("pe")
    assert lmp.numpy.extract_atom("x")[: len(water.COORD), 0].min() == pytest.approx(
        -0.05
    )

    # The last cell has temperature one. Atoms outside the fix group receive zero.
    # Keep fix ttm alive: it adds forces but no potential energy, and some
    # LAMMPS versions leave its atom callbacks registered after unfix.
    lmp.commands_list(
        [
            "compute tagged moving property/atom type",
            f"{pair} aparam_from_compute tagged",
            "pair_coeff * *",
            "run 0",
        ]
    )
    assert energy == pytest.approx(lmp.get_thermo("pe"), abs=1e-10)


def _check_parameters(
    lmp: Lammps,
    reference_eval: Callable[..., tuple[np.ndarray, ...]],
    fparam: float,
    aparam: np.ndarray,
    derivative_source: str | None = None,
) -> None:
    """Compare LAMMPS with direct model evaluation on the initial coordinates."""

    def evaluate(frame_parameter: float) -> tuple[np.ndarray, ...]:
        return reference_eval(
            pt2_file,
            water.COORD.reshape(1, -1),
            np.diag(water.BOX[1:6:2]).reshape(1, -1),
            type_all - 1,
            fparam=np.array([[frame_parameter]]),
            aparam=aparam.reshape(1, -1),
        )

    energy, force, _ = evaluate(fparam)
    assert lmp.get_thermo("pe") == pytest.approx(energy.item())
    np.testing.assert_allclose(
        np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3),
        force[0],
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    if derivative_source is not None:
        eps = 1.0e-6
        energies = [evaluate(fparam + offset)[0].item() for offset in [-eps, eps]]
        reference = (energies[1] - energies[0]) / (2.0 * eps)
        assert lmp.extract_compute("dedn", 0, 0) == pytest.approx(
            reference, rel=1.0e-4, abs=1.0e-4
        )


def test_override_default_fparam(
    lmp: Lammps, reference_eval: Callable[..., tuple[np.ndarray, ...]]
) -> None:
    """A constant frame parameter overrides the model default."""
    lmp.commands_list(
        [
            f"pair_style deepmd {pt2_file} fparam 0.5 aparam 0.25852028",
            "pair_coeff * *",
            "run 0",
        ]
    )
    _check_parameters(lmp, reference_eval, 0.5, np.full(len(water.COORD), 0.25852028))
    lmp.command("run 1")


@pytest.mark.parametrize("source", ["compute", "fix", "atom_compute"])
def test_parameter_source_lookup(
    lmp: Lammps, reference_eval: Callable[..., tuple[np.ndarray, ...]], source: str
) -> None:
    """Read fix/compute parameters through the supported LAMMPS API."""
    # A missing global source must not silently pass via default_fparam.
    fparam = 0.5
    aparam = np.full(len(water.COORD), 0.25852028)
    # Keep coordinates fixed while ave/time samples its input.
    lmp.command("unfix 1")
    if source == "compute":
        lmp.command(f"variable atom_parameter atom {fparam}")
        lmp.command("compute parameter all reduce ave v_atom_parameter")
        options = f"fparam_from_compute parameter aparam {aparam[0]}"
        derivative_source = "c_parameter"
    elif source == "fix":
        lmp.command(f"variable parameter equal {fparam}")
        lmp.command("fix parameter all ave/time 1 1 1 v_parameter")
        options = f"fparam_from_fix parameter aparam {aparam[0]}"
        derivative_source = "f_parameter"
    else:
        # Assign by atom ID so a broadcast or reordering changes the result.
        aparam = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        lmp.command("fix values all property/atom d_parameter")
        for atom_id, value in enumerate(aparam, start=1):
            lmp.command(f"set atom {atom_id} d_parameter {value}")
        lmp.command("compute parameter all property/atom d_parameter")
        options = f"fparam {fparam} aparam_from_compute parameter"
        derivative_source = None
    lmp.command(f"pair_style deepmd {pt2_file.resolve()} {options}")
    lmp.command("pair_coeff * *")
    lmp.command("run 1")
    if derivative_source is not None:
        lmp.command(f"compute dedn all deepmd/fparam/dedn {derivative_source}")
        lmp.command("thermo_style custom step pe c_dedn")
    lmp.command("run 0")
    _check_parameters(lmp, reference_eval, fparam, aparam, derivative_source)


def test_compute_sources_match_explicit_parameters(
    lmp: Lammps, data_file: Path
) -> None:
    """Use zero temperature and the atom type as the frame and atom inputs."""
    lmp.commands_list(
        [
            "compute frame_value all temp",
            "compute atom_value all property/atom type",
            f"pair_style deepmd {pt2_file_no_default} fparam_from_compute frame_value "
            "aparam_from_compute atom_value",
            "pair_coeff * *",
            "run 0",
        ]
    )
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as explicit:
        explicit.commands_list(atomic_lammps_commands(data_file, masses=(16,)))
        explicit.commands_list(
            [
                f"pair_style deepmd {pt2_file_no_default} fparam 0.0 aparam 1.0",
                "pair_coeff * *",
                "run 0",
            ]
        )
        assert lmp.get_thermo("pe") == pytest.approx(explicit.get_thermo("pe"))
        assert np.array(lmp.gather_atoms("f", 1, 3)) == pytest.approx(
            np.array(explicit.gather_atoms("f", 1, 3))
        )


def _energy_and_dedn(
    data_file: Path, fparam: float, *, from_fix: bool
) -> tuple[float, float | None]:
    """Sample the second component of a fix vector at the current step."""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data_file, masses=(16,)))
        options = f"fparam {fparam}"
        if from_fix:
            lmp.commands_list(
                [
                    f"variable fp equal {fparam}",
                    "variable dummy equal 0.0",
                    "fix fpfix all ave/time 1 1 1 v_dummy v_fp",
                ]
            )
            options = "fparam_from_fix fpfix 2"
        lmp.command(
            f"pair_style deepmd {pt2_file_no_default} {options} aparam 0.25852028"
        )
        lmp.command("pair_coeff * *")
        if from_fix:
            lmp.command("compute dedn all deepmd/fparam/dedn f_fpfix[2]")
            lmp.command("thermo_style custom step pe c_dedn")
        lmp.command("run 1")
        derivative = lmp.extract_compute("dedn", 0, 0) if from_fix else None
        return lmp.get_thermo("pe"), derivative


def test_pair_fparam_from_fix(data_file: Path) -> None:
    """Compare the vector source to a direct input and a numerical derivative."""
    fparam = 0.25852028
    eps = 1.0e-6
    energy, dedn = _energy_and_dedn(data_file, fparam, from_fix=True)
    direct, _ = _energy_and_dedn(data_file, fparam, from_fix=False)
    assert energy == pytest.approx(direct)
    minus, plus = [
        _energy_and_dedn(data_file, fparam + shift, from_fix=True)[0]
        for shift in (-eps, eps)
    ]
    assert dedn == pytest.approx((plus - minus) / (2 * eps), rel=1.0e-4, abs=1.0e-4)


@pytest.mark.parametrize("use_compute", [False, True])
def test_minimize_parameter_source(tmp_path: Path, use_compute: bool) -> None:
    frame = "fparam_from_compute temperature" if use_compute else "fparam 0"
    commands = [
        "units metal",
        "atom_style atomic",
        "atom_modify map yes",
        "region box block 0 12 0 12 0 12",
        "create_box 1 box",
        "create_atoms 1 single 5 5 5",
        "create_atoms 1 single 6 5 5",
        "mass 1 16",
        "compute temperature all temp",
        f'pair_style deepmd "{pt2_file}" {frame} aparam 0.25852028',
        "pair_coeff * *",
        "run 0",
        'print "RUN_COMPLETED"',
        "minimize 0 1e-6 2 10",
    ]
    run = subprocess.run(
        ["lmp", "-log", "none"],
        input="\n".join(commands) + "\n",
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert "RUN_COMPLETED" in run.stdout.splitlines(), run.stdout
    if use_compute:
        assert run.returncode != 0
        assert (
            "Compute-derived model parameters are unsupported during minimization"
            in run.stdout + run.stderr
        )
    else:
        assert run.returncode == 0, run.stdout + run.stderr
