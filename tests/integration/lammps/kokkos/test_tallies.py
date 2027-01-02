# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom energy and virial tallies across changes in atom count and capacity."""

import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest


@pytest.mark.kokkos
@pytest.mark.parametrize(
    ("spin", "newton"), [(False, True), (True, False)], ids=["deepmd", "dpa4spin"]
)
def test_per_atom_energy_survives_capacity_growth(spin: bool, newton: bool) -> None:
    from tests.integration.lammps.fixtures.launch import (
        kokkos_options,
    )
    from tests.integration.lammps.fixtures.models import (
        MODEL_DIR,
    )

    style = "dpa4spin/kk" if spin else "deepmd/kk"
    model = MODEL_DIR / f"deeppot_dpa4_canonical{'_spin' if spin else ''}.pt2"
    # With Newton on, LAMMPS sends VIRIAL_FDOTR. The pair must still report
    # the global virial explicitly because folded forces omit image offsets.
    options = kokkos_options(1, suffix=False, newton=newton)
    # Keep Kokkos initialization/finalization and native allocator errors local
    # to this simulation.
    subprocess.run(
        [sys.executable, __file__, style, str(model), *options], check=True, timeout=180
    )


def _check_growth(style: str, model: Path, options: list[str]) -> None:
    from lammps import (
        LMP_STYLE_ATOM,
        LMP_TYPE_ARRAY,
        LMP_TYPE_VECTOR,
        lammps,
    )

    spin = style == "dpa4spin/kk"
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none", *options])
    try:
        lmp.commands_list(
            [
                "units metal",
                f"atom_style {'spin' if spin else 'atomic'}/kk",
                "atom_modify map yes",
                "region box block 0 20.1 0 20 0 20 units box",
                "create_box 2 box",
                # The pair spans x with a displacement near a float32
                # rounding boundary. Both orientations must be independent
                # of the neighbor skin.
                # Keep one neighbor per interacting atom so that changing
                # capacity cannot change the order of a force reduction.
                "create_atoms 1 single 19.600000062 4 4 units box",
                "create_atoms 2 single 12 12 12 units box",
                "create_atoms 1 single 1.0 4.6 4.7 units box",
                "mass * 1",
                "run_style verlet/kk",
                f"pair_style {style} {model}",
                "pair_coeff * * Ni NULL" if spin else "pair_coeff * *",
                "compute eat all pe/atom pair",
                "compute esum all reduce sum c_eat",
                "compute centroid all centroid/stress/atom NULL pair",
                "compute vsum all reduce sum c_centroid[1]",
                "compute pvir all pressure NULL pair",
                "thermo_style custom step pe c_esum c_vsum pxx pyy pzz pxy pxz pyz",
                "thermo_modify norm no press pvir",
            ]
        )

        def tallies(steps: int = 0) -> np.ndarray:
            lmp.command(f"run {steps}")
            count = lmp.extract_setting("nlocal")
            energy = lmp.numpy.extract_compute("eat", LMP_STYLE_ATOM, LMP_TYPE_VECTOR)
            virial = lmp.numpy.extract_compute(
                "centroid", LMP_STYLE_ATOM, LMP_TYPE_ARRAY
            )
            ids = lmp.numpy.extract_atom("id")[:count]
            rows = np.column_stack((energy[:count], virial[:count]))[np.argsort(ids)]
            assert np.max(np.abs(rows[:, 0])) > 1e-8
            np.testing.assert_allclose(
                rows[:, 0].sum(), lmp.get_thermo("pe"), rtol=1e-5
            )
            # The first six centroid columns sum to the negative of the global
            # pressure tensor times the volume, without a kinetic term.
            pressure = np.array(
                [lmp.get_thermo("p" + k) for k in ("xx", "yy", "zz", "xy", "xz", "yz")]
            )
            assert np.all(np.max(np.abs(rows[:, 1:]), axis=0) > 1e-8)
            np.testing.assert_allclose(
                rows[:, 1:7].sum(axis=0) / lmp.get_thermo("vol"),
                -pressure,
                rtol=5e-4,
                atol=1e-5,
            )
            if spin:
                np.testing.assert_array_equal(rows[1], 0.0)
            return rows

        original = tallies()
        assert lmp.extract_setting("newton_pair") == int(not spin)
        capacity = lmp.extract_setting("nmax")
        # Grow the backing arrays while keeping the evaluated system unchanged.
        lmp.command("group transient empty")
        lmp.command(
            f"create_atoms 1 random {capacity} 74123 box units box group transient"
        )
        assert lmp.extract_setting("nmax") > capacity
        lmp.command("delete_atoms group transient compress no")
        assert lmp.get_natoms() == 3
        np.testing.assert_allclose(tallies(), original, rtol=1e-5, atol=1e-7)

        # Adding a second, independent pair grows the active model rows
        # without changing the interactions of the first pair.
        lmp.command("create_atoms 1 single 11 5 5 units box group transient")
        lmp.command("create_atoms 1 single 11.6 5.7 5.9 units box group transient")
        grown = tallies()
        assert len(grown) == len(original) + 2
        np.testing.assert_allclose(grown[:-2], original, rtol=1e-5, atol=1e-7)
        assert np.all(np.abs(grown[-2:, 0]) > 1e-8)
        assert np.all(np.max(np.abs(grown[-2:, 1:]), axis=1) > 1e-8)
        np.testing.assert_allclose(tallies(), grown, rtol=1e-5, atol=1e-7)

        # A wide skin adds periodic images beyond the force cutoff. Keep
        # the atoms fixed while the compact edge count is validated during
        # warmup, capture and replay on the same neighbor list.
        lmp.command("neighbor 20 bin")
        lmp.command("neigh_modify every 128 delay 0 check no")
        np.testing.assert_allclose(tallies(6), grown, rtol=1e-5, atol=1e-7)
        lmp.command("delete_atoms group transient compress no")
        np.testing.assert_allclose(tallies(), original, rtol=1e-5, atol=1e-7)
    finally:
        lmp.finalize()


if __name__ == "__main__":
    _check_growth(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
