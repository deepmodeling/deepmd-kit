# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the stored magnetic force through the registered LAMMPS adapter.

The native-spin pair styles store the precession magnetic force of the
LAMMPS SPIN package, |m|/hbar times -dE/dS.
"""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from .constants import (
    HBAR_METAL,
)
from .launch import (
    run_lmp,
)
from .models import (
    MODEL_DIR,
)
from .pair import (
    Lammps,
    run_pressure,
)
from .spin import (
    set_pair_scale,
)
from .systems import (
    MAGNETIC_COORD,
    write_magnetic_data,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from pathlib import (
        Path,
    )

_MODEL = MODEL_DIR / "deeppot_dpa4c_spin_lmp.pt2"
_BOX = np.array([0.0, 6.0, 0.0, 6.0, 0.0, 6.0, 0.0, 0.0, 0.0])


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    path = tmp_path / "nio.lmp"
    write_magnetic_data(path, _BOX, MAGNETIC_COORD)
    return path


@contextmanager
def _system(data_file: Path, style: str = "dpa4spin") -> Iterator[Lammps]:
    model = _MODEL
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        for command in (
            "units metal",
            "atom_style spin",
            "atom_modify map yes",
            f"read_data {data_file.resolve()}",
            "mass 1 58.6934",
            "mass 2 15.9994",
            f"pair_style {style} {model.resolve()}",
            "pair_coeff * * Ni O",
            "neighbor 2.0 bin",
            "compute fmprop all property/atom fmx fmy fmz",
            "compute spprop all property/atom spx spy spz sp",
            "run 0",
        ):
            lmp.command(command)
        yield lmp


def _gather(lmp: Lammps, name: str, columns: int) -> np.ndarray:
    return np.array(lmp.gather(name, 1, columns)).reshape(-1, columns)


@pytest.mark.parametrize("magnitude", [0.0, 1e-8, 0.2], ids=["zero", "tiny", "finite"])
def test_precession_matches_energy_gradient(tmp_path: Path, magnitude: float) -> None:
    """Check every component of |m|/hbar * (-dE/dS), including at S=0."""
    data_file = tmp_path / "nio.lmp"
    write_magnetic_data(data_file, _BOX, MAGNETIC_COORD, magnitude=magnitude)
    with _system(data_file) as lmp:
        analytic = _gather(lmp, "c_fmprop", 3)[0]
        initial = _gather(lmp, "c_spprop", 4)[0]
        moment = initial[:3] * initial[3]
        eps = 1e-5
        gradient = np.empty(3)
        for component in range(3):
            energies = []
            for sign in (1, -1):
                displaced = moment.copy()
                displaced[component] += sign * eps
                norm = np.linalg.norm(displaced)
                direction = displaced / norm
                # Both displaced norms are positive even when the centre is S=0.
                # LAMMPS's set command rejects an exactly zero magnitude.
                lmp.command(
                    f"set atom 1 spin/atom {norm:.17g} "
                    + " ".join(f"{value:.17g}" for value in direction)
                )
                lmp.command("run 0")
                energies.append(lmp.get_thermo("pe"))
            gradient[component] = -(energies[0] - energies[1]) / (2 * eps)
    assert np.all(np.abs(gradient) > 1e-9), (
        "Every tested spin component must be live",
        gradient,
    )
    # Check components separately: a norm-only comparison could hide a sign
    # error in a small transverse component. A zero moment stores exactly zero.
    factor = initial[3] / HBAR_METAL
    np.testing.assert_allclose(
        analytic, factor * gradient, rtol=5e-3, atol=1e-11 * factor
    )


def test_deepspin_matches_dpa4spin(data_file: Path) -> None:
    """pair_style deepspin stores the outputs dpa4spin does."""
    with _system(data_file) as lmp:
        expected = {name: _gather(lmp, name, 3) for name in ("c_fmprop", "f")}
        energy = lmp.get_thermo("pe")
    assert np.linalg.norm(expected["c_fmprop"]) > 1e-8
    np.testing.assert_array_equal(expected["c_fmprop"][0], 0.0)
    with _system(data_file, style="deepspin") as lmp:
        for name, value in expected.items():
            np.testing.assert_allclose(
                _gather(lmp, name, 3), value, rtol=1e-10, atol=1e-14
            )
        assert lmp.get_thermo("pe") == pytest.approx(energy, rel=1e-12)


def test_pair_scale_and_repeated_compute(data_file: Path) -> None:
    """Exercise the actual extract/scale and force accumulation paths."""
    with _system(data_file) as lmp:
        magnetic_force = _gather(lmp, "c_fmprop", 3)
        force = _gather(lmp, "f", 3)
        energy = lmp.get_thermo("pe")
        set_pair_scale(lmp, 2.75)
        for _ in range(2):
            lmp.command("run 0")
            np.testing.assert_allclose(
                _gather(lmp, "c_fmprop", 3),
                2.75 * magnetic_force,
                rtol=1e-10,
                atol=1e-14,
            )
            np.testing.assert_allclose(
                _gather(lmp, "f", 3), 2.75 * force, rtol=1e-10, atol=1e-14
            )
            assert lmp.get_thermo("pe") == pytest.approx(2.75 * energy, rel=1e-12)


@pytest.mark.parametrize(
    "kokkos",
    [False, pytest.param(True, marks=pytest.mark.kokkos)],
    ids=["host", "kokkos"],
)
def test_change_units_after_pair_style(tmp_path: Path, kokkos: bool) -> None:
    model = _MODEL.with_name("deeppot_dpa4c_spin_lmp_kokkos.pt2") if kokkos else _MODEL
    assert model.is_file(), model
    args = None
    if kokkos:
        args = [
            "-k",
            "on",
            "g",
            "1",
            "-sf",
            "kk",
            "-pk",
            "kokkos",
            "newton",
            "on",
            "neigh",
            "half",
            "gpu/aware",
            "off",
        ]
    style = "dpa4spin/kk" if kokkos else "dpa4spin"
    commands = (
        "units metal\natom_style spin\natom_modify map yes\n"
        f"pair_style {style} {model}\nunits real\n"
        "region box block 0 10 0 10 0 10\ncreate_box 2 box\n"
        "create_atoms 1 single 3 3 3\nmass * 12\npair_coeff * * Ni O\nrun 0\n"
    )
    run_lmp(tmp_path, commands, kokkos=args, diagnostic="requires units metal")


@pytest.mark.parametrize("style", ["dpa4spin", "deepspin"])
def test_host_spin_overlay_pressure(style: str) -> None:
    model = _MODEL
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        assert lmp.has_style("pair", style)
        for command in (
            "units metal",
            "atom_style spin",
            "atom_modify map yes",
            "region box block 0 13 0 13 0 13",
            "create_box 2 box",
            "create_atoms 1 single 12.4 6 6",
            "create_atoms 2 single 0.7 6.3 6.1",
            "mass * 12",
            "set atom * spin/atom 1.2 0 0 1",
            f'pair_style {style} "{model}"',
            "pair_coeff * * Ni O",
        ):
            lmp.command(command)
        reference = run_pressure(lmp)
        lmp.command(f'pair_style hybrid/overlay {style} "{model}" zero 4.0')
        lmp.command(f"pair_coeff * * {style} Ni O")
        lmp.command("pair_coeff * * zero")
        overlay = run_pressure(lmp)

    assert np.linalg.norm(reference) > 0
    np.testing.assert_allclose(overlay, reference, rtol=1e-5, atol=1e-5)
