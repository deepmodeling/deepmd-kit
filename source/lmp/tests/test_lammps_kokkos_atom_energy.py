# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom energy and virial tallies across changes in atom count and capacity."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import constants
import numpy as np
import pytest
from lammps_test_utils import (
    CENTROID_ORDER,
)

_INFER = Path(__file__).resolve().parents[2] / "tests" / "infer"


@pytest.mark.skipif(
    os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1",
    reason="Requires the CUDA Kokkos plugin and canonical fixtures",
)
@pytest.mark.parametrize("spin", [False, True], ids=["deepmd", "dpa4spin"])
def test_per_atom_energy_survives_capacity_growth(spin: bool) -> None:
    style = "dpa4spin/kk" if spin else "deepmd/kk"
    model = _INFER / f"deeppot_dpa4_canonical{'_spin' if spin else ''}.pt2"
    # Keep Kokkos initialization/finalization and native allocator errors local
    # to this simulation.
    subprocess.run(
        [sys.executable, __file__, style, str(model)], check=True, timeout=180
    )


def _check_growth(style: str, model: Path) -> None:
    from lammps import (
        LMP_STYLE_ATOM,
        LMP_TYPE_ARRAY,
        LMP_TYPE_VECTOR,
        lammps,
    )

    spin = style == "dpa4spin/kk"
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none", "-k", "on", "g", "1"])
    try:
        lmp.commands_list(
            [
                "package kokkos neigh full newton off",
                "units metal",
                f"atom_style {'spin' if spin else 'atomic'}/kk",
                "atom_modify map yes",
                "region box block 0 20 0 20 0 20 units box",
                "create_box 2 box",
                # An off-axis pair exercises all nine centroid components.
                # Keep one neighbor per interacting atom so that changing
                # capacity cannot change the order of a force reduction.
                "create_atoms 1 single 4 4 4 units box",
                "create_atoms 2 single 12 12 12 units box",
                "create_atoms 1 single 4.8 4.6 4.7 units box",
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

        def tallies() -> np.ndarray:
            lmp.command("run 0")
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
        lmp.command("delete_atoms group transient compress no")
        np.testing.assert_allclose(tallies(), original, rtol=1e-5, atol=1e-7)
    finally:
        lmp.finalize()


def test_triclinic_pair_tallies(tmp_path: Path) -> None:
    """Compare the seven full-step scalars with atomic tallies during NPT."""
    if os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1":
        pytest.skip("requires the CUDA Kokkos plugin and compressed DPA4C fixture")
    model = _INFER / "deeppot_dpa4c_canonical.pt2"
    # Each H sees only O within 4 angstrom. One of the two bonds crosses x.
    setup = f"""units metal
atom_style atomic/kk
atom_modify map yes
region cell prism 0 20 0 20 0 20 0.75 -0.25 0.2 units box
create_box 2 cell
create_atoms 1 single 19 4 4 units box
create_atoms 2 single 1 5.2 5.4 units box
create_atoms 2 single 16.8 3.2 2.9 units box
mass 1 16
mass 2 2
pair_style deepmd/kk "{model}"
pair_coeff * * O H
neighbor 1 bin
neigh_modify every 10 delay 0 check no
timestep 0.0001
velocity all create 100 98231
fix integrate all npt/kk temp 100 100 0.1 tri 0 0 1
compute energy all pe pair
compute vir all pressure NULL pair
variable volume equal vol
variable width equal lx
fix record all ave/time 1 1 1 c_energy c_vir[*] v_volume v_width file frame.dat format " %.17g"
"""
    atomic = """compute e all pe/atom pair
compute s all stress/atom NULL pair
compute c all centroid/stress/atom NULL pair
"""

    def run(name: str, tallies: bool) -> tuple[np.ndarray, np.ndarray]:
        folder = tmp_path / name
        folder.mkdir()
        script = folder / "in.lmp"
        fields = "c_e c_s[*] c_c[*]" if tallies else ""
        script.write_text(
            setup
            + (atomic if tallies else "")
            + f"""dump d all custom 1 atoms.dat id x y z fx fy fz {fields}
dump_modify d sort id header no format float %.17g
run 24
"""
        )
        result = subprocess.run(
            [
                os.environ["DEEPMD_KOKKOS_LMP"],
                *"-k on g 1 -sf kk -pk kokkos neigh full newton off gpu/aware off".split(),
                "-in",
                str(script),
            ],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        table = np.loadtxt(folder / "frame.dat")
        np.testing.assert_array_equal(table[:, 0], np.arange(25))
        # pressure = virial * nktv2p / volume for the pair term alone.
        table[:, 2:8] *= table[:, 8:9] / constants.nktv2p
        rows = np.loadtxt(folder / "atoms.dat").reshape(25, 3, -1)
        assert np.isfinite(table).all() and np.isfinite(rows).all()
        return table[:, 1:], rows[:, :, 1:]

    # Per-atom virials force the native path. Independently recover each
    # bond's stress from the H force and its minimum-image displacement.
    ref, atoms = run("atomic", True)
    bonds = atoms[:, 1:, :3] - atoms[:, :1, :3]
    bonds[:, 0, 0] += ref[:, 8]
    stress = -atoms[:, 1:, 3:6, None] * bonds[:, :, None, :]
    edges = stress.reshape(25, 2, 9)[:, :, CENTROID_ORDER]
    total = edges.sum(axis=1)
    half = np.concatenate((total[:, None], edges), axis=1)[:, :, :6] / 2
    centroid = atoms[:, :, 13:] / constants.nktv2p
    assert not np.allclose(centroid[:, :, :6], half, atol=1e-7)
    np.testing.assert_allclose(
        atoms[:, :, 7:13] / constants.nktv2p, half, rtol=5e-4, atol=1e-7
    )
    np.testing.assert_allclose(centroid.sum(axis=1), total, rtol=5e-4, atol=1e-7)
    np.testing.assert_allclose(ref[:, 0], atoms[:, :, 6].sum(axis=1), rtol=1e-5)
    np.testing.assert_allclose(ref[:, 1:7], -total[:, :6], rtol=5e-4, atol=1e-7)

    values, rows = run("global", False)
    assert np.all(np.ptp(ref[:, :7], axis=0) > 1e-8)
    assert np.ptp(ref[:, 7]) > 0
    np.testing.assert_allclose(rows, atoms[:, :, :6], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(values, ref, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    _check_growth(sys.argv[1], Path(sys.argv[2]))
