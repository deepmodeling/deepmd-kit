# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise a nonzero Kokkos CUDA device from MPI rank zero."""

import os
import warnings
from pathlib import (
    Path,
)

import numpy as np
import pytest
from kokkos_test_utils import (
    dpa4c_model,
    run_lammps,
)


@pytest.mark.parametrize("style", ["deepmd/kk", "dpa4spin/kk"])
def test_explicit_cuda_device(tmp_path: Path, style: str) -> None:
    require_two = os.environ.get("DEEPMD_KOKKOS_TWO_GPUS_REQUIRED") == "1"
    if not require_two and os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1":
        pytest.skip("requires the matching Kokkos LAMMPS build")
    if require_two:
        import torch
    else:
        torch = pytest.importorskip("torch")
    if torch.cuda.device_count() < 2:
        if require_two:
            pytest.fail("two visible CUDA devices are required")
        warnings.warn(
            "Two-device Kokkos regression requires two visible CUDA devices",
            stacklevel=1,
        )
        pytest.skip("requires two visible CUDA devices")
    spin = style == "dpa4spin/kk"
    model, species = dpa4c_model(spin)
    energies = []
    forces = []
    for device in (0, 1):
        script = tmp_path / "in.lmp"
        dump = tmp_path / f"forces-{device}"
        script.write_text(
            f"units metal\natom_style {'spin' if spin else 'atomic'}\n"
            "atom_modify map yes\nregion box block 0 20 0 20 0 20 units box\n"
            "create_box 1 box\ncreate_atoms 1 single 6 6 6 units box\n"
            "create_atoms 1 single 7.25 6.1 6 units box\nmass * 12\n"
            + ("set atom * spin/atom 1.2 0 0 1\n" if spin else "")
            + f"pair_style {style} {model}\npair_coeff * * {species}\n"
            'run 0\nprint "ENERGY $(pe:%.17g)"\n'
            f"write_dump all custom {dump} id fx fy fz modify sort id format float %.17g\n"
        )
        run = run_lammps(script, device=device)
        output = run.stdout + run.stderr
        assert run.returncode == 0, output
        assert f"to gpu {device}" in output, output
        energies.append(
            float(
                next(
                    line.split()[1]
                    for line in run.stdout.splitlines()
                    if line.startswith("ENERGY ")
                )
            )
        )
        forces.append(np.loadtxt(dump, skiprows=9)[:, 1:])
    assert np.max(np.abs(forces[0])) > 0
    np.testing.assert_allclose(energies[1], energies[0], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(forces[1], forces[0], atol=1e-5, rtol=1e-5)
