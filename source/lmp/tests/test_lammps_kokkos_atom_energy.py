# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom energy and virial tallies across changes in atom count and capacity."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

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


@pytest.mark.skipif(
    os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1",
    reason="Requires the CUDA Kokkos plugin and canonical fixtures",
)
@pytest.mark.parametrize("ranks", [1, 2])
def test_pair_stress_across_periodic_boundary(tmp_path: Path, ranks: int) -> None:
    import torch

    model = _INFER / "deeppot_dpa4c_canonical.pt2"
    # Both H atoms interact with O but are beyond each other's 4 A cutoff.
    # Translate across a periodic boundary, then leave one MPI rank empty.
    # Sample every two and three steps to exercise all four request modes.
    inputs = []
    for name, x in (("cross", 19), ("local", 5)):
        inputs.append(f"""clear
units metal
processors {ranks} 1 1
atom_style atomic/kk
atom_modify map yes
region box block 0 20 0 20 0 20 units box
create_box 2 box
create_atoms 1 single {x} 4 4 units box
create_atoms 2 single {(x + 2) % 20} 5.2 5.4 units box
create_atoms 2 single {x - 2.2} 3.2 2.9 units box
mass * 1
pair_style deepmd/kk "{model}"
pair_coeff * *
compute s all stress/atom NULL pair
compute c all centroid/stress/atom NULL pair
dump a all custom 2 {name}.s.* id x y z fx fy fz c_s[*]
dump b all custom 3 {name}.c.* id c_c[*]
dump_modify a sort id format float %.17g
dump_modify b sort id format float %.17g
run 6
undump b
dump_modify a every 1
group moving id 2
fix move moving move linear 10 0 0 units box
run 4
""")
    infile = tmp_path / "stress.in"
    infile.write_text("".join(inputs))
    result = subprocess.run(
        [
            os.environ.get("DPA4SPIN_KOKKOS_MPIEXEC", "mpirun"),
            "-np",
            str(ranks),
            os.environ["DEEPMD_KOKKOS_LMP"],
            "-k",
            "on",
            "g",
            str(min(ranks, torch.cuda.device_count())),
            "-sf",
            "kk",
            "-pk",
            "kokkos",
            "neigh",
            "full",
            "newton",
            "off",
            "comm",
            "host",
            "gpu/aware",
            "off",
            "-in",
            str(infile),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Each H force determines both directed contributions combined on
    # its bond. Use the minimum image O-H vectors to get -r (x) F.
    nktv2p = 1.6021765e6
    centroid = np.loadtxt(tmp_path / "cross.c.0", skiprows=9)[:, 1:] / nktv2p
    for name in ("cross", "local"):
        for step in (0, 2, 4, 6, 7, 8, 9, 10):
            pair = np.loadtxt(tmp_path / f"{name}.s.{step}", skiprows=9)
            bonds = pair[1:, 1:4] - pair[0, 1:4]
            bonds -= 20 * np.rint(bonds / 20)
            stress = -bonds[:, :, None] * pair[1:, None, 4:7]
            edges = stress.reshape(2, 9)[:, [0, 4, 8, 1, 2, 5, 3, 6, 7]]
            total = edges.sum(axis=0)
            half = np.vstack((total, edges))[:, :6] / 2
            np.testing.assert_allclose(pair[:, 7:] / nktv2p, half, rtol=5e-4, atol=1e-7)
            if step == 0:
                assert not np.allclose(centroid[:, :6], half, atol=1e-7)
                np.testing.assert_allclose(
                    centroid.sum(axis=0), total, rtol=5e-4, atol=1e-7
                )
        for step in (0, 3, 6):
            values = np.loadtxt(tmp_path / f"{name}.c.{step}", skiprows=9)
            np.testing.assert_allclose(
                values[:, 1:] / nktv2p, centroid, rtol=5e-4, atol=1e-7
            )


if __name__ == "__main__":
    _check_growth(sys.argv[1], Path(sys.argv[2]))
