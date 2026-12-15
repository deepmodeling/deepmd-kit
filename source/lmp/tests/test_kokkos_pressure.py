# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import subprocess
import zipfile
from pathlib import (
    Path,
)

import numpy as np
import pytest


@pytest.mark.parametrize("base", ["deepmd", "dpa4spin"])
def test_kokkos_pressure(tmp_path, base):
    if os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1":
        pytest.skip("requires CUDA Kokkos LAMMPS")
    import torch

    lmp = Path(os.environ["DEEPMD_KOKKOS_LMP"])
    assert lmp.is_absolute() and lmp.is_file(), lmp
    model = (
        Path(__file__).resolve().parents[2]
        / "tests/infer"
        / (
            "deeppot_dpa4c_canonical.pt2"
            if base == "deepmd"
            else "deeppot_dpa4c_spin_lmp_kokkos.pt2"
        )
    )
    with zipfile.ZipFile(model) as archive:
        species = json.loads(archive.read("model/extra/metadata.json"))["type_map"][0]

    def pressure(style, newton, per_atom, ranks=1, *, scale=None):
        args = [lmp]
        if style.endswith("/kk"):
            args += [
                "-k",
                "on",
                "g",
                str(min(torch.cuda.device_count(), ranks)),
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                *(
                    [
                        "newton",
                        newton.split()[0],
                        "neigh",
                        "full" if newton == "off" else "half",
                    ]
                    if newton
                    else []
                ),
                *(["comm/pair/forward", "host"] if scale == "atom" else []),
                "gpu/aware",
                "off",
            ]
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
            + (
                "compute pa all centroid/stress/atom NULL virial\ncompute s all reduce sum c_pa[1]\n"
                if per_atom
                else ""
            )
            + "thermo_style custom step pxx pyy pzz pxy pxz pyz"
            + (" c_s" if per_atom else "")
            + "\nthermo_modify format float %.16g\nrun 0\nwrite_dump all custom forces id fx fy fz modify sort id format float %.16g\n"
        )
        if ranks > 1:
            args = [
                os.environ.get("DPA4SPIN_KOKKOS_MPIEXEC", "mpirun"),
                "-np",
                str(ranks),
                *args,
            ]
        run = subprocess.run(
            [*args, "-log", "none", "-in", str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if ranks > 1 and newton in ("on", "off on"):
            assert run.returncode != 0
            assert (
                f"Multi-rank {base}/kk requires newton off" in run.stdout + run.stderr
            )
            return None
        assert run.returncode == 0, run.stdout + run.stderr
        header = next(
            i
            for i, line in enumerate(run.stdout.splitlines())
            if line.split()[:2] == ["Step", "Pxx"]
        )
        return np.asarray(run.stdout.splitlines()[header + 1].split()[1:7], dtype=float)

    for mode in ("on", "off on"):
        pressure(f"{base}/kk", mode, False, ranks=2)
    reference = pressure(base, "on", False)
    reference_forces = np.loadtxt(tmp_path / "forces", skiprows=9)
    # LAMMPS hybrid/scaled does not support atom_style spin.
    if base == "deepmd":
        for scale in ("equal", "atom"):
            # Atom-style weights scale forces but contribute no explicit global virial.
            actual = pressure("deepmd/kk", "on", False, scale=scale)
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
    default = pressure(f"{base}/kk", None, False, ranks=2)
    np.testing.assert_allclose(default, reference, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "forces", skiprows=9),
        reference_forces,
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.all(np.abs(reference) > 1e-6), reference
    for newton in ("on", "off"):
        for per_atom in (False, True):
            np.testing.assert_allclose(
                pressure(f"{base}/kk", newton, per_atom),
                reference,
                rtol=1e-4,
                atol=1e-5,
                err_msg=f"{newton=}, {per_atom=}",
            )
