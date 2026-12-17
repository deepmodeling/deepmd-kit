# SPDX-License-Identifier: LGPL-3.0-or-later
import os

import numpy as np
import pytest
from kokkos_test_utils import (
    dpa4c_model,
    run_lammps,
)


@pytest.mark.parametrize("base", ["deepmd", "dpa4spin"])
def test_kokkos_pressure(tmp_path, base):
    if os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1":
        pytest.skip("requires CUDA Kokkos LAMMPS")
    model, species = dpa4c_model(base == "dpa4spin")

    def pressure(style, newton, *, per_atom=False, ranks=1, scale=None):
        package = ()
        if newton:
            package = (
                "newton",
                newton.split()[0],
                "neigh",
                "full" if newton == "off" else "half",
            )
        if scale == "atom":
            package += ("comm/pair/forward", "host")
        thermo = "thermo_style custom step pxx pyy pzz pxy pxz pyz"
        run_zero = "\nthermo_modify format float %.16g\nrun 0\n"
        script = tmp_path / "pressure.in"
        script.write_text(
            f"units metal\natom_style {'spin' if base == 'dpa4spin' else 'atomic'}\natom_modify map yes\n"
            + (f"newton {newton}\n" if newton else "")
            + f"processors {ranks} 1 1\n"
            + "region box block 0 20 0 20 0 20 units box\ncreate_box 1 box\n"
            "create_atoms 1 single 9.5 6 6 units box\n"
            "create_atoms 1 single 10.75 6.1 6.4 units box\n"
            "create_atoms 1 single 9.9 7.5 6.2 units box\nmass * 12\n"
            + ("set atom * spin/atom 1.2 0 0 1\n" if base == "dpa4spin" else "")
            + "velocity all set 0 0 0\n"
            + (
                f"variable scale {scale} 0.5\npair_style hybrid/scaled/kk v_scale {style} {model}\npair_coeff * * {style} {species}\n"
                if scale
                else f"pair_style {style} {model}\npair_coeff * * {species}\n"
            )
            + thermo
            + run_zero
            + (
                "compute pa all centroid/stress/atom NULL virial\ncompute s all reduce sum c_pa[1]\n"
                + thermo
                + " c_s"
                + run_zero
                if per_atom
                else ""
            )
            + "write_dump all custom forces id fx fy fz modify sort id format float %.16g\n"
        )
        run = run_lammps(
            script, ranks=ranks, kokkos=style.endswith("/kk"), package=package
        )
        if ranks > 1 and newton in ("on", "off on"):
            assert run.returncode != 0
            assert (
                f"Multi-rank {base}/kk requires newton off" in run.stdout + run.stderr
            )
            return None
        assert run.returncode == 0, run.stdout + run.stderr
        lines = run.stdout.splitlines()
        rows = [
            np.asarray(lines[i + 1].split()[1:], dtype=float)
            for i, line in enumerate(lines)
            if line.split()[:2] == ["Step", "Pxx"]
        ]
        assert len(rows) == (2 if per_atom else 1), run.stdout
        if per_atom:
            np.testing.assert_allclose(rows[1][:6], rows[0], rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(
                -rows[1][6] / 20**3, rows[1][0], rtol=1e-4, atol=1e-5
            )
        return rows[0]

    for mode in ("on", "off on"):
        pressure(f"{base}/kk", mode, ranks=2)
    reference = pressure(base, "on")
    reference_forces = np.loadtxt(tmp_path / "forces", skiprows=9)
    # LAMMPS hybrid/scaled does not support atom_style spin.
    if base == "deepmd":
        for scale in ("equal", "atom"):
            # Atom-style weights scale forces but contribute no explicit global virial.
            actual = pressure("deepmd/kk", "on", scale=scale)
            np.testing.assert_allclose(
                actual,
                0.5 * reference if scale == "equal" else 0.0,
                rtol=1e-4,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.loadtxt(tmp_path / "forces", skiprows=9)[:, 1:],
                0.5 * reference_forces[:, 1:],
                rtol=1e-4,
                atol=1e-5,
            )
    default = pressure(f"{base}/kk", None, ranks=2)
    np.testing.assert_allclose(default, reference, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "forces", skiprows=9),
        reference_forces,
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.all(np.abs(reference) > 1e-6), reference
    for newton in ("on", "off"):
        np.testing.assert_allclose(
            pressure(f"{base}/kk", newton, per_atom=True),
            reference,
            rtol=1e-4,
            atol=1e-5,
            err_msg=f"{newton=}",
        )
