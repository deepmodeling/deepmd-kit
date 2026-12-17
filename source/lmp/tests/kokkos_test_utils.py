# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C fixtures and LAMMPS launch options for Kokkos tests."""

import json
import os
import subprocess
import zipfile
from pathlib import (
    Path,
)


def dpa4c_model(spin: bool) -> tuple[Path, str]:
    filename = (
        "deeppot_dpa4c_spin_lmp_kokkos.pt2" if spin else "deeppot_dpa4c_canonical.pt2"
    )
    model = Path(__file__).resolve().parents[2] / "tests/infer" / filename
    with zipfile.ZipFile(model) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
    return model, metadata["type_map"][0]


def run_lammps(
    script: Path,
    *,
    executable: Path | None = None,
    ranks: int = 1,
    kokkos: bool = True,
    package: tuple[str, ...] = (),
    device: int | None = None,
) -> subprocess.CompletedProcess[str]:
    if executable is None:
        executable = Path(os.environ["DEEPMD_KOKKOS_LMP"])
    assert executable.is_absolute() and executable.is_file(), executable
    args = []
    if ranks > 1:
        args.extend(
            [os.environ.get("DPA4SPIN_KOKKOS_MPIEXEC", "mpirun"), "-np", str(ranks)]
        )
    args.append(str(executable))
    if kokkos:
        import torch

        devices = (
            ["1", "d", str(device)]
            if device is not None
            else [str(min(torch.cuda.device_count(), ranks))]
        )
        args.extend(
            [
                "-k",
                "on",
                "g",
                *devices,
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                *package,
                "gpu/aware",
                "off",
            ]
        )
    return subprocess.run(
        [*args, "-log", "none", "-in", str(script)],
        cwd=script.parent,
        capture_output=True,
        text=True,
        timeout=180,
    )
