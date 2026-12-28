# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test LAMMPS with default_fparam (PyTorch backend)."""

import importlib
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
from lammps import lammps as Lammps
from lammps_test_utils import (
    atomic_lammps_commands,
    remove_test_files,
    require_backend,
)
from write_lmp_data import (
    write_lmp_data,
)

pth_file = (
    Path(__file__).parent.parent.parent
    / "tests"
    / "infer"
    / "fparam_aparam_default.pth"
)
data_file = Path(__file__).parent / "data.lmp"

# expected values from fparam_aparam_default.pth with default_fparam=[0.25852028]
expected_ae = np.array(
    [
        -1.038271223729637e-01,
        -7.285433579124989e-02,
        -9.467600492266426e-02,
        -1.467050207422953e-01,
        -7.660561676973243e-02,
        -7.277296000253175e-02,
    ]
)
expected_e = np.sum(expected_ae)
expected_f = np.array(
    [
        6.622266941151356e-02,
        5.278739714221517e-02,
        2.265728009692279e-02,
        -2.606048291367521e-02,
        -4.538812303131843e-02,
        1.058247419681242e-02,
        1.679392617013225e-01,
        -2.257826240741907e-03,
        -4.490146347357200e-02,
        -1.148364179422036e-01,
        -1.169790528013792e-02,
        6.140403441496690e-02,
        -8.078778123309406e-02,
        -5.838879041789346e-02,
        6.773641084621368e-02,
        -1.247724902386317e-02,
        6.494524782787654e-02,
        -1.174787360813438e-01,
    ]
).reshape(6, 3)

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
type_OH = np.array([1, 1, 1, 1, 1, 1])


def setup_module() -> None:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    # Initialize Python autograd before the LAMMPS C++ backend uses it.
    importlib.import_module("torch")
    write_lmp_data(box, coord, type_OH, data_file)


def teardown_module() -> None:
    remove_test_files(data_file)


def _lammps(data_file) -> Lammps:
    lmp = Lammps(cmdargs=["-log", "none", "-screen", "none"])
    lmp.commands_list(atomic_lammps_commands(data_file, masses=(16,)))
    return lmp


def _forces(lmp) -> np.ndarray:
    count = lmp.extract_global("nlocal")
    tags = lmp.numpy.extract_atom("id")[:count]
    return lmp.numpy.extract_atom("f")[:count][np.argsort(tags)].copy()


@pytest.fixture
def lammps():
    lmp = _lammps(data_file=data_file)
    yield lmp
    lmp.close()


def _check_parameters(
    lammps: Lammps,
    reference_eval: Callable[..., tuple[np.ndarray, ...]],
    fparam: float,
    aparam: np.ndarray,
    derivative_source: str | None = None,
) -> None:
    """Compare LAMMPS with direct model evaluation on the initial coordinates."""

    def evaluate(frame_parameter: float) -> tuple[np.ndarray, ...]:
        return reference_eval(
            pth_file,
            coord.reshape(1, -1),
            np.diag(box[1:6:2]).reshape(1, -1),
            type_OH - 1,
            fparam=np.array([[frame_parameter]]),
            aparam=aparam.reshape(1, -1),
        )

    energy, force, _ = evaluate(fparam)
    assert lammps.get_thermo("pe") == pytest.approx(energy.item())
    np.testing.assert_allclose(_forces(lammps), force[0], rtol=1.0e-6, atol=1.0e-8)
    if derivative_source is not None:
        eps = 1.0e-6
        energies = [evaluate(fparam + offset)[0].item() for offset in [-eps, eps]]
        reference = (energies[1] - energies[0]) / (2.0 * eps)
        assert lammps.extract_compute("dedn", 0, 0) == pytest.approx(
            reference, rel=1.0e-4, abs=1.0e-4
        )


@pytest.mark.parametrize("fparam", [None, 0.5], ids=["default", "explicit"])
def test_pair_deepmd_default_fparam(
    lammps: Lammps,
    reference_eval: Callable[..., tuple[np.ndarray, ...]],
    fparam: float | None,
) -> None:
    """Check the model default and a constant override with the same aparam."""
    aparam = 0.25852028
    options = f"aparam {aparam}"
    if fparam is not None:
        options = f"fparam {fparam} {options}"
    lammps.command(f"pair_style deepmd {pth_file.resolve()} {options}")
    lammps.command("pair_coeff * *")
    lammps.command("run 0")
    if fparam is None:
        assert lammps.get_thermo("pe") == pytest.approx(expected_e)
        np.testing.assert_allclose(
            _forces(lammps), expected_f, rtol=1.0e-6, atol=1.0e-8
        )
    else:
        _check_parameters(lammps, reference_eval, fparam, np.full(len(coord), aparam))
    lammps.command("run 1")


@pytest.mark.parametrize("source", ["compute", "fix", "atom_compute"])
def test_parameter_source_lookup(
    lammps: Lammps, reference_eval: Callable[..., tuple[np.ndarray, ...]], source: str
) -> None:
    """Read fix/compute parameters through the supported LAMMPS API."""
    # A missing global source must not silently pass via default_fparam.
    fparam = 0.5
    aparam = np.full(len(coord), 0.25852028)
    # Keep coordinates fixed while ave/time samples its input.
    lammps.command("unfix 1")
    if source == "compute":
        lammps.command(f"variable atom_parameter atom {fparam}")
        lammps.command("compute parameter all reduce ave v_atom_parameter")
        options = f"fparam_from_compute parameter aparam {aparam[0]}"
        derivative_source = "c_parameter"
    elif source == "fix":
        lammps.command(f"variable parameter equal {fparam}")
        lammps.command("fix parameter all ave/time 1 1 1 v_parameter")
        options = f"fparam_from_fix parameter aparam {aparam[0]}"
        derivative_source = "f_parameter"
    else:
        # Assign by atom ID so a broadcast or reordering changes the result.
        aparam = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        lammps.command("fix values all property/atom d_parameter")
        for atom_id, value in enumerate(aparam, start=1):
            lammps.command(f"set atom {atom_id} d_parameter {value}")
        lammps.command("compute parameter all property/atom d_parameter")
        options = f"fparam {fparam} aparam_from_compute parameter"
        derivative_source = None
    lammps.command(f"pair_style deepmd {pth_file.resolve()} {options}")
    lammps.command("pair_coeff * *")
    lammps.command("run 1")
    if derivative_source is not None:
        lammps.command(f"compute dedn all deepmd/fparam/dedn {derivative_source}")
        lammps.command("thermo_style custom step pe c_dedn")
    lammps.command("run 0")
    _check_parameters(lammps, reference_eval, fparam, aparam, derivative_source)
