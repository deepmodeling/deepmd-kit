# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame and atom parameters for LAMMPS .pt2 models."""

from collections.abc import (
    Callable,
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
from tests.integration.lammps.fixtures.launch import (
    run_lmp,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_COMMANDS,
    Lammps,
    atomic_lammps_commands,
    check_water_outputs,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

pt2_file = MODEL_DIR / "fparam_aparam_default.pt2"
pt2_file_no_default = MODEL_DIR / "fparam_aparam.pt2"


@pytest.fixture
def lmp(oxygen_data: Path) -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(atomic_lammps_commands(oxygen_data, masses=(16,)))
        yield instance


@pytest.mark.parametrize(
    ("model", "frame", "section"),
    [
        (pt2_file, "", "default"),
        (pt2_file, "fparam 0.5", "override"),
        (pt2_file_no_default, "fparam 0.25852028", "default"),
    ],
)
def test_pair_deepmd_fparam_aparam(
    lmp: Lammps, model: Path, frame: str, section: str
) -> None:
    """Check both default selection and a distinct explicit frame condition."""
    ref = read_expected_ref(pt2_file.with_suffix(".expected"))[section]
    lmp.command(f"pair_style deepmd {model.resolve()} {frame} aparam 0.25852028")
    lmp.command("pair_coeff * *")
    lmp.commands_list(CENTROID_COMMANDS)
    lmp.command("run 0")
    check_water_outputs(lmp, ref, "metal", centroid=True)
    lmp.command("run 1")


@pytest.mark.parametrize(
    ("unit", "diagnostic"),
    [
        ("K,eV", "Expected one unit per column for aparam"),
        ("\u00a0\u3000", "Empty column unit for aparam"),
        ("K\x00", "without embedded nulls"),
    ],
)
def test_invalid_parameter_unit(tmp_path: Path, unit: str, diagnostic: str) -> None:
    """Python and the native reader reject malformed units before evaluation."""
    from deepmd.deploy.package import (
        inspect,
    )
    from tests.python.deploy.entries.frames import (
        rewrite_manifest,
    )

    def change(manifest: dict) -> None:
        for entry in manifest["entries"]:
            for slot in entry["inputs"]:
                if slot["name"] == "aparam":
                    slot["unit"] = unit

    invalid = rewrite_manifest(pt2_file, tmp_path / "invalid.pt2", change)
    with pytest.raises(ValueError, match="aparam"):
        inspect(invalid)
    run_lmp(
        tmp_path,
        ["units metal", f'pair_style deepmd "{invalid}" aparam 1'],
        diagnostic=diagnostic,
    )


@pytest.mark.parametrize(
    ("model", "frame", "kelvin_per_unit"),
    [
        (pt2_file, "", 1.0),
        (pt2_file_no_default, "fparam 0.1", 1.602176634e-19 / 1.380649e-23),
    ],
)
def test_ttm_periodic_cell(
    lmp: Lammps, tmp_path: Path, model: Path, frame: str, kelvin_per_unit: float
) -> None:
    """An atom just below xlo samples the last x cell of a noncubic grid."""
    if not lmp.has_style("fix", "ttm"):
        pytest.skip("LAMMPS was built without fix ttm")
    temperatures = tmp_path / "grid.dat"
    # One eV of thermal energy corresponds to (joules per eV) / k_B kelvin.
    temperatures.write_text(
        "".join(
            f"{i} 1 1 {value * kelvin_per_unit}\n"
            for i, value in enumerate((0.25, 0.5, 1.0), start=1)
        )
    )
    pair = f"pair_style deepmd {model.resolve()} {frame}"
    # Atom 3 moves from x = 0.25 to -0.05 before the next neighbor rebuild.
    lmp.commands_list(
        [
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

    # The last cell supplies one model unit. Atoms outside the group receive zero.
    # The temperature fix adds forces but no potential energy.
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
    reference_eval: Callable[..., dict[str, np.ndarray]],
    fparam: float,
    aparam: np.ndarray,
    *,
    model: Path,
    derivative: bool = False,
) -> None:
    """Compare LAMMPS with direct model evaluation on the initial coordinates."""
    coord, cell, types, _, _ = water.oxygen_inputs()

    def evaluate(frame_parameter: float) -> dict[str, np.ndarray]:
        return reference_eval(
            model,
            coord.reshape(1, -1),
            cell.reshape(1, -1),
            types,
            fparam=np.array([[frame_parameter]]),
            aparam=aparam.reshape(1, -1),
        )

    values = evaluate(fparam)
    assert lmp.get_thermo("pe") == pytest.approx(values["energy"].item())
    np.testing.assert_allclose(
        np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3),
        values["force"][0],
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    if derivative:
        eps = 1.0e-6
        energies = [
            evaluate(fparam + offset)["energy"].item() for offset in [-eps, eps]
        ]
        reference = (energies[1] - energies[0]) / (2.0 * eps)
        assert lmp.extract_compute("dedn", 0, 0) == pytest.approx(
            reference, rel=1.0e-4, abs=1.0e-4
        )


@pytest.mark.parametrize("source", ["compute", "fix", "fix_vector", "atom_compute"])
def test_parameter_source_lookup(
    lmp: Lammps, reference_eval: Callable[..., dict[str, np.ndarray]], source: str
) -> None:
    """Read fix/compute parameters through the supported LAMMPS API."""
    # A missing global source must not silently pass via default_fparam.
    model = pt2_file_no_default if source == "fix_vector" else pt2_file
    fparam = 0.5
    aparam = np.full(len(water.COORD), water.DEFAULT_FPARAM)
    # Keep coordinates fixed while ave/time samples its input.
    lmp.command("unfix 1")
    if source == "compute":
        lmp.command(f"variable atom_parameter atom {fparam}")
        lmp.command("compute parameter all reduce ave v_atom_parameter")
        options = f"fparam_from_compute parameter aparam {aparam[0]}"
        derivative_source = "c_parameter"
    elif source in ("fix", "fix_vector"):
        lmp.command(f"variable parameter equal {fparam}")
        if source == "fix_vector":
            lmp.command("variable dummy equal 0")
            lmp.command("fix parameter all ave/time 1 1 1 v_dummy v_parameter")
            options = f"fparam_from_fix parameter 2 aparam {aparam[0]}"
            derivative_source = "f_parameter[2]"
        else:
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
    lmp.command(f"pair_style deepmd {model.resolve()} {options}")
    lmp.command("pair_coeff * *")
    lmp.command("run 1")
    if derivative_source is not None:
        lmp.command(f"compute dedn all deepmd/fparam/dedn {derivative_source}")
        lmp.command("thermo_style custom step pe c_dedn")
    lmp.command("run 0")
    _check_parameters(
        lmp,
        reference_eval,
        fparam,
        aparam,
        model=model,
        derivative=derivative_source is not None,
    )


@pytest.mark.parametrize(
    ("integrator", "source"), [("verlet", "c_mean[1]"), ("respa 2 2", "v_source")]
)
def test_dedn_refreshes_compute(lmp: Lammps, integrator: str, source: str) -> None:
    """A vector used only by dedn must follow the current step on extract."""
    lmp.commands_list(
        [
            f"run_style {integrator}",
            f"pair_style deepmd {pt2_file} fparam 0.5 aparam 0.25",
            "pair_coeff * *",
            "velocity all set 0.5 0 0 units box",
            "compute mean all reduce ave vx vy",
            "variable source equal c_mean[1]",
            f"compute dedn all deepmd/fparam/dedn {source} 0.01",
            "variable avg equal vcm(all,x)",
            "compute explicit all deepmd/fparam/dedn v_avg 0.01",
            "run 0",
        ]
    )
    initial = lmp.extract_compute("dedn", 0, 0)
    lmp.command("velocity all set 1.0 0 0 units box")
    lmp.command("reset_timestep 1")
    actual = lmp.extract_compute("dedn", 0, 0)
    expected = lmp.extract_compute("explicit", 0, 0)
    assert initial != pytest.approx(expected)
    assert actual == pytest.approx(expected)


def test_compute_sources_match_explicit_parameters(
    lmp: Lammps, reference_eval: Callable[..., dict[str, np.ndarray]]
) -> None:
    """Use zero temperature and the atom type as the frame and atom inputs."""
    lmp.commands_list(
        [
            "compute fparam all temp",
            "compute atom_value all property/atom type",
            f"pair_style deepmd {pt2_file_no_default} fparam_from_compute fparam "
            "aparam_from_compute atom_value",
            "pair_coeff * *",
            "run 0",
        ]
    )
    _check_parameters(
        lmp, reference_eval, 0.0, np.ones(len(water.COORD)), model=pt2_file_no_default
    )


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
    diagnostic = "Compute-derived model parameters are unsupported during minimization"
    output = run_lmp(tmp_path, commands, diagnostic=diagnostic if use_compute else None)
    assert "RUN_COMPLETED" in output.splitlines(), output


def test_midstep_compute_does_not_taint_post_integrate_consumers(
    lmp: Lammps,
) -> None:
    """Mid-step Pair::compute lookups must not leave half-step compute caches."""
    lmp.commands_list(
        [
            "velocity all create 300.0 12345 dist gaussian",
            "compute bath all temp",
            "compute ref all temp",
            "compute ke_used all ke/atom",
            "compute ke_ref all ke/atom",
            "compute p_bath all pressure bath",
            "compute p_ref all pressure ref",
            f"pair_style deepmd {pt2_file_no_default.resolve()} "
            "fparam_from_compute bath aparam_from_compute ke_used",
            "pair_coeff * *",
            "thermo 1",
            "thermo_style custom step c_p_bath c_p_ref",
            "run 1",
        ]
    )
    assert lmp.get_thermo("c_p_bath") == pytest.approx(
        lmp.get_thermo("c_p_ref"), rel=0, abs=1e-12
    )
    # Without thermo on step 2, extract_compute reads invoked_* directly.
    lmp.command("thermo 0")
    lmp.command("run 1")
    assert lmp.extract_compute("bath", 0, 0) == pytest.approx(
        lmp.extract_compute("ref", 0, 0), rel=0, abs=1e-12
    )
    np.testing.assert_allclose(
        np.array(lmp.numpy.extract_compute("ke_used", 1, 1), copy=True),
        np.array(lmp.numpy.extract_compute("ke_ref", 1, 1), copy=True),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("consumer", ["pair", "dedn"])
def test_fix_frame_parameter_checks_global_freq(tmp_path: Path, consumer: str) -> None:
    """Reject global fix reads on steps that are not multiples of global_freq."""
    commands = [
        "units metal",
        "atom_style atomic",
        "atom_modify map yes",
        "region box block 0 12 0 12 0 12",
        "create_box 1 box",
        "create_atoms 1 single 5 5 5",
        "create_atoms 1 single 6 5 5",
        "mass 1 16",
        "fix int all nve",
        "variable param equal step+0.5",
        "fix avg all ave/time 1 1 5 v_param",
    ]
    if consumer == "pair":
        commands.extend(
            [
                f'pair_style deepmd "{pt2_file}" fparam_from_fix avg aparam 0.25852028',
                "pair_coeff * *",
                "run 2",
            ]
        )
    else:
        commands.extend(
            [
                f'pair_style deepmd "{pt2_file}" fparam 0.5 aparam 0.25852028',
                "pair_coeff * *",
                "compute dedn all deepmd/fparam/dedn f_avg",
                "thermo 1",
                "thermo_style custom step pe c_dedn",
                "run 2",
            ]
        )
    run_lmp(
        tmp_path,
        commands,
        diagnostic="Fix 'avg' does not provide fparam at step 1.",
    )
