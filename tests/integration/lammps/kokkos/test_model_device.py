# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise a nonzero Kokkos CUDA device from MPI rank zero."""

import os
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.deploy.package import (
    inspect,
)
from tests.integration.lammps.fixtures.launch import (
    read_force_dump,
    run_lmp,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)


@pytest.mark.kokkos
@pytest.mark.parametrize(
    ("style", "filename"),
    [
        ("deepmd/kk", "deeppot_dpa4c_canonical.pt2"),
        ("dpa4spin/kk", "deeppot_dpa4c_spin_lmp_kokkos.pt2"),
    ],
)
def test_explicit_cuda_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, style: str, filename: str
) -> None:
    import torch

    if torch.cuda.device_count() < 2:
        if os.environ.get("DEEPMD_KOKKOS_TWO_GPUS_REQUIRED") == "1":
            pytest.fail("two visible CUDA devices are required")
        pytest.skip("requires two visible CUDA devices")
    model = MODEL_DIR / filename
    assert model.is_file(), model
    species = inspect(model).type_map[0]
    spin = style == "dpa4spin/kk"
    energies = []
    forces = []
    for device in (0, 1):
        dump = tmp_path / f"forces-{device}"
        commands = (
            f"units metal\natom_style {'spin' if spin else 'atomic'}\n"
            "atom_modify map yes\nregion box block 0 20 0 20 0 20 units box\n"
            "create_box 1 box\ncreate_atoms 1 single 6 6 6 units box\n"
            "create_atoms 1 single 7.25 6.1 6 units box\nmass * 12\n"
            + ("set atom * spin/atom 1.2 0 0 1\n" if spin else "")
            + f"pair_style {style} {model}\npair_coeff * * {species}\n"
            'run 0\nprint "ENERGY $(pe:%.17g)"\n'
            f"write_dump all custom {dump} id fx fy fz modify sort id format float %.17g\n"
        )
        prefix = tmp_path / f"step-{device}"
        monkeypatch.setenv("DP_PROFILER", str(prefix))
        output = run_lmp(
            tmp_path,
            commands,
            kokkos=[
                "-k",
                "on",
                "g",
                "1",
                "d",
                str(device),
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                "gpu/aware",
                "off",
            ],
        )
        # The host geometry and the model execution must use the same device.
        (trace,) = tmp_path.glob(f"{prefix.name}.*.log")
        assert trace.name.endswith(f".gpu{device}.log")
        records = trace.read_text()
        assert "event=geometry rank=0 " in records
        assert "event=replay scope=local " in records
        energies.append(
            float(
                next(
                    line.split()[1]
                    for line in output.splitlines()
                    if line.startswith("ENERGY ")
                )
            )
        )
        assert np.isfinite(energies[-1]), device
        forces.append(read_force_dump(dump, 2))
    assert np.max(np.abs(forces[0])) > 0
    np.testing.assert_allclose(energies[1], energies[0], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(forces[1], forces[0], atol=1e-5, rtol=1e-5)
