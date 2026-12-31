# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolate malformed LAMMPS options so a parser crash fails only its own case."""

import sys
from pathlib import (
    Path,
)

import pytest

from .launch import (
    kokkos_options,
    run_command,
    run_lmp,
)
from .models import (
    MODEL_DIR,
)
from .pair import (
    atomic_lammps_commands,
)

MODELS = {
    "deepmd": MODEL_DIR / "deeppot_sea.pt2",
    "deepspin": MODEL_DIR / "deeppot_dpa_spin.pt2",
}


def _run_lammps(
    *commands: str,
    diagnostic: str | None = None,
    extract: tuple[str, int, int] = ("", 0, 0),
) -> None:
    """Run the Python binding with the plugin selected by the test environment."""
    driver = Path(__file__).with_name("driver.py")
    run_command(
        [sys.executable, str(driver), *map(str, extract), *commands],
        cwd=Path.cwd(),
        ranks=None,
        timeout=60,
        diagnostic=diagnostic,
    )


def test_deviation_preserves_model(tmp_path: Path) -> None:
    """An existing output can name the same file as a later ensemble member."""
    model = tmp_path / "input.pt2"
    original = MODELS["deepmd"].read_bytes()
    model.write_bytes(original)
    output = tmp_path / "report.out"
    output.hardlink_to(model)
    _run_lammps(
        "units metal",
        f"pair_style deepmd {MODELS['deepmd']} {model} out_file {output}",
        diagnostic=f"refers to input model {model}",
    )
    assert model.read_bytes() == original


@pytest.mark.parametrize(
    ("style", "options", "message"),
    [
        ("deepmd", "relative -1", "relative requires a finite nonnegative level."),
        ("deepmd", "relative", "relative requires a force level."),
        ("deepspin", "relative_v atomic", "relative_v requires a virial level."),
        (
            "deepspin",
            "virtual_len atomic",
            "virtual_len expects 1 numeric value per spin type, got 0.",
        ),
        (
            "deepmd",
            "spin_norm 0.4",
            "Illegal spin_norm, the model carries its spin parameters and takes "
            "no spin_norm option",
        ),
        (
            "deepspin",
            "fparam_from_fix bath",
            "For deepspin, use fparam or fparam_from_compute instead of fparam_from_fix.",
        ),
    ],
)
def test_invalid_pair_style_options(style: str, options: str, message: str) -> None:
    """Diagnose missing values and unsupported sources at the option boundary."""
    _run_lammps(
        "units metal",
        f"pair_style {style} {MODELS[style]} {options}",
        diagnostic=f"ERROR: {message} (",
    )


def test_nonnumeric_frame_parameter() -> None:
    _run_lammps(
        "units metal",
        f"pair_style deepmd {MODEL_DIR / 'fparam_aparam.pt2'} fparam invalid aparam 0.25",
        diagnostic="Expected floating point parameter",
    )


def test_deepspin_accepts_complete_option_values() -> None:
    """Keep the valid combined option path covered alongside negative cases."""
    _run_lammps(
        "units metal",
        f"pair_style deepspin {MODELS['deepspin']} relative 1.0 relative_v 2.0 "
        "virtual_len 0.4 spin_norm 1.2737 atomic",
    )


@pytest.mark.parametrize(
    ("compute", "options", "message"),
    [
        (
            "",
            "fparam_from_compute missing_frame_value aparam 0.25852028",
            "compute missing_frame_value for fparam is not found",
        ),
        (
            "",
            "fparam 0.25852028 aparam_from_compute missing_atom_value",
            "compute missing_atom_value for aparam is not found",
        ),
        (
            "compute atom_value all property/atom x",
            "fparam_from_compute atom_value aparam 0.25852028",
            "compute atom_value does not provide a scalar for fparam",
        ),
        (
            "compute frame_vector all reduce sum x y",
            "fparam_from_compute frame_vector aparam 0.25852028",
            "compute frame_vector does not provide a scalar for fparam",
        ),
        (
            "compute frame_value all temp",
            "fparam 0.25852028 aparam_from_compute frame_value",
            "compute frame_value does not provide per-atom data for aparam",
        ),
        (
            "compute atom_array all property/atom x y",
            "fparam 0.25852028 aparam_from_compute atom_array",
            "compute atom_array does not provide a per-atom vector for aparam",
        ),
    ],
)
def test_invalid_compute_sources_report_controlled_error(
    oxygen_data: Path, compute: str, options: str, message: str
) -> None:
    """Exercise invalid compute outputs outside the test runner process."""
    commands = atomic_lammps_commands(oxygen_data, masses=(16,))
    if compute:
        commands.append(compute)
    _run_lammps(
        *commands,
        f"pair_style deepmd {MODEL_DIR / 'fparam_aparam.pt2'} {options}",
        "pair_coeff * *",
        "run 0",
        diagnostic=f"ERROR: {message} (",
    )


@pytest.mark.parametrize(
    "kokkos",
    [False, pytest.param(True, marks=pytest.mark.kokkos)],
    ids=["host", "kokkos"],
)
def test_pair_deepmd_rejects_spin_atoms(tmp_path: Path, kokkos: bool) -> None:
    """Both host deepmd and deepmd/kk must reject atom_style spin."""
    style = "deepmd/kk" if kokkos else "deepmd"
    model = MODEL_DIR / "deeppot_dpa4c_canonical.pt2" if kokkos else MODELS["deepmd"]
    commands = [
        "units metal",
        "atom_style spin",
        "atom_modify map yes",
        "region box block 0 10 0 10 0 10",
        "create_box 2 box",
        "create_atoms 1 single 5 5 5",
        "mass * 16",
        f"pair_style {style} {model}",
        "pair_coeff * *",
        "run 0",
    ]
    diagnostic = f"ERROR: Pair style {style} does not support spin atoms."
    if kokkos:
        run_lmp(tmp_path, commands, kokkos=kokkos_options(1), diagnostic=diagnostic)
    else:
        _run_lammps(*commands, diagnostic=diagnostic)


@pytest.mark.parametrize(
    ("tail", "message"),
    [
        (
            [
                "variable s string 0.5",
                "compute dedn all deepmd/fparam/dedn v_s",
                "thermo_style custom step c_dedn",
                "run 0",
            ],
            "Variable source 's' for compute deepmd/fparam/dedn must be an equal-style variable.",
        ),
        (
            ["compute dedn all deepmd/fparam/dedn c_dedn"],
            "compute deepmd/fparam/dedn cannot reference itself.",
        ),
        (
            [
                "compute a all deepmd/fparam/dedn c_b",
                "compute b all deepmd/fparam/dedn c_a",
                "thermo_style custom step c_a",
                "run 0",
            ],
            "Circular reference to compute deepmd/fparam/dedn a.",
        ),
        (
            [
                "variable x equal 1",
                "compute dedn all deepmd/fparam/dedn v_x 1e-18",
                "thermo_style custom step c_dedn",
                "run 0",
            ],
            "compute deepmd/fparam/dedn requires distinct finite perturbations "
            "on both sides of the source. Check the source and adjust delta.",
        ),
    ],
    ids=["non-equal-variable", "self-reference", "cycle", "rounded-delta"],
)
def test_dedn_rejects_invalid_source(
    oxygen_data: Path, tail: list[str], message: str
) -> None:
    """Reject invalid sources and unrepresentable finite differences."""
    _run_lammps(
        *atomic_lammps_commands(oxygen_data, masses=(16,)),
        f"pair_style deepmd {MODEL_DIR / 'fparam_aparam.pt2'} fparam 0.5 aparam 0.25",
        "pair_coeff * *",
        *tail,
        diagnostic=f"ERROR: {message} (",
    )


@pytest.mark.parametrize("reset", ["pre-init", "replace", "reload", "coeff"])
def test_dedn_rejects_inactive_pair_on_extract(oxygen_data: Path, reset: str) -> None:
    """The pair and its neighbor list must belong to the current model."""
    style = (
        f"pair_style deepmd {MODEL_DIR / 'fparam_aparam.pt2'} fparam 0.5 aparam 0.25"
    )
    commands = [
        *atomic_lammps_commands(oxygen_data, masses=(16,)),
        style,
        "pair_coeff * *",
        "variable x equal 0.5",
        "compute dedn all deepmd/fparam/dedn v_x",
    ]
    if reset != "pre-init":
        commands.extend(["thermo_style custom step c_dedn", "run 0"])
        if reset == "replace":
            commands.append("pair_style zero 4.0")
        elif reset == "reload":
            commands.append(style)
        if reset != "reload":
            commands.append("pair_coeff * *")
        commands.append("reset_timestep 1")
    message = (
        "deepmd/fparam/dedn requires run 0 after pair_style or pair_coeff"
        if reset in ("reload", "coeff")
        else "compute deepmd/fparam/dedn must be initialized with an active "
        "pair_style deepmd before evaluation."
    )
    _run_lammps(*commands, extract=("dedn", 0, 0), diagnostic=f"ERROR: {message} (")


def test_deeptensor_requires_neighbor_list(water_data: dict[str, Path]) -> None:
    _run_lammps(
        *atomic_lammps_commands(water_data["metal"]),
        "pair_style zero 4",
        "pair_coeff * *",
        f"compute tensor all deeptensor/atom {MODEL_DIR / 'deeptensor_dipole.pt2'}",
        extract=("tensor", 1, 2),
        diagnostic="Compute deeptensor/atom requires run 0 before extraction",
    )


def test_relative_deviation_zero_denominator(tmp_path: Path) -> None:
    model = MODELS["deepmd"]
    _run_lammps(
        "units metal",
        "region box block 0 20 0 20 0 20",
        "create_box 2 box",
        "create_atoms 1 single 5 5 5",
        "mass * 16",
        f"pair_style deepmd {model} {model} relative 0 out_freq 1 out_file {tmp_path / 'md.out'}",
        "pair_coeff * *",
        "run 0",
        diagnostic="Zero denominator in relative model deviation.",
    )
