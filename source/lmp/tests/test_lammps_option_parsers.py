# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for malformed DeePMD LAMMPS option lists.

The existing LAMMPS tests exercise complete, valid option lists. These cases
run out of process so a future out-of-bounds parser regression fails one test
without crashing the entire pytest worker.
"""

import os
import subprocess as sp
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest
import water_reference as water
from lammps_test_utils import (
    atomic_lammps_commands,
)
from write_lmp_data import (
    write_lmp_data,
)

INFER = Path(__file__).parents[2] / "tests" / "infer"
MODELS = {
    "deepmd": INFER / "deeppot_sea.pt2",
    "deepspin": INFER / "deeppot_dpa_spin.pt2",
}

_LAMMPS_RUNNER = """
import os
import sys

from lammps import lammps

lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
try:
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lmp.command(f"plugin load {plugin}")
    for command in sys.argv[1:]:
        lmp.command(command)
finally:
    lmp.close()
"""


def _run_lammps(*commands: str) -> sp.CompletedProcess[str]:
    """Isolate malformed commands that could crash an unfixed LAMMPS parser."""
    return sp.run(
        [sys.executable, "-c", _LAMMPS_RUNNER, *commands],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=os.environ.copy(),
    )


def _assert_lammps_error(result: sp.CompletedProcess[str], message: str) -> None:
    """Require the controlled diagnostic, not merely a crashed subprocess."""
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert f"ERROR: {message} (" in output, output


@pytest.mark.parametrize("suffix", ["", " atomic"], ids=["missing", "keyword"])
@pytest.mark.parametrize(
    ("style", "option", "message"),
    [
        ("deepmd", "relative", "Illegal relative, not provided"),
        ("deepmd", "relative_v", "Illegal relative_v, not provided"),
        ("deepspin", "relative", "Illegal relative, not provided"),
        ("deepspin", "relative_v", "Illegal relative_v, not provided"),
        ("deepspin", "virtual_len", "Illegal virtual_len, the dimension should be 1"),
        ("deepspin", "spin_norm", "Illegal spin_norm, the dimension should be 1"),
    ],
)
def test_pair_style_rejects_missing_option_value(
    style: str, option: str, message: str, suffix: str
) -> None:
    result = _run_lammps(
        "units metal", f"pair_style {style} {MODELS[style]} {option}{suffix}"
    )
    _assert_lammps_error(result, message)


@pytest.mark.parametrize("option", ["virtual_len", "spin_norm"])
def test_nonspin_model_rejects_spin_vector_option(option: str) -> None:
    result = _run_lammps(
        "units metal", f"pair_style deepmd {MODELS['deepmd']} {option} 0.4"
    )
    _assert_lammps_error(
        result,
        f"Illegal {option}, the model carries its spin parameters and takes "
        f"no {option} option",
    )


def test_deepspin_accepts_complete_option_values() -> None:
    """Keep the valid combined option path covered alongside negative cases."""
    result = _run_lammps(
        "units metal",
        f"pair_style deepspin {MODELS['deepspin']} relative 1.0 relative_v 2.0 "
        "virtual_len 0.4 spin_norm 1.2737 atomic",
    )
    assert result.returncode == 0, result.stdout + result.stderr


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
    tmp_path: Path, compute: str, options: str, message: str
) -> None:
    """Exercise invalid compute outputs outside the test runner process."""
    data = tmp_path / "data.lmp"
    write_lmp_data(water.BOX, water.COORD, np.ones(len(water.COORD), dtype=int), data)
    commands = atomic_lammps_commands(data, masses=(16,))
    if compute:
        commands.append(compute)
    result = _run_lammps(
        *commands,
        f"pair_style deepmd {INFER / 'fparam_aparam.pt2'} {options}",
        "pair_coeff * *",
        "run 0",
    )
    _assert_lammps_error(result, message)
