# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run isolated LAMMPS instances and read their atom-ID ordered output."""

from __future__ import (
    annotations,
)

import os
import signal
import subprocess
import sys
import tempfile
from contextlib import (
    suppress,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from tests.cases.data.paths import (
    REPO_ROOT,
)

# MPICH Hydra supplies MPI_LOCALRANKID after spawning each process. LAMMPS
# reads PMI_LOCAL_RANK when assigning Kokkos devices. Keep launcher-provided
# mappings and translate only a complete single-node group before exec.
_KOKKOS_RANK = """
local_rank="$SLURM_LOCALID$FLUX_TASK_LOCAL_ID$MPT_LRANK$MV2_COMM_WORLD_LOCAL_RANK"
local_rank="$local_rank$OMPI_COMM_WORLD_LOCAL_RANK$PMI_LOCAL_RANK$PALS_LOCAL_RANKID"
if [ -z "$local_rank" ] && [ "$MPI_LOCALNRANKS" = "$1" ] && [ -n "$MPI_LOCALRANKID" ]; then
    export PMI_LOCAL_RANK="$MPI_LOCALRANKID"
fi
shift
exec "$@"
"""


def run_command(
    command: list[str],
    *,
    cwd: Path,
    ranks: int | None,
    timeout: float,
    diagnostic: str | None,
) -> str:
    """Stop the entire MPI process group on timeout, including ranks with open pipes."""
    if ranks is not None:
        if ranks > 1 and os.environ.get("DEEPMD_KOKKOS_TWO_GPUS_REQUIRED") == "1":
            command = ["sh", "-c", _KOKKOS_RANK, "sh", str(ranks), *command]
        command = ["mpirun", "-n", str(ranks), *command]
    with subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            pytest.fail(f"{command} exceeded {timeout:g} seconds\n{output}")
        # Both the LAMMPS executable and the Python driver exit with status 1
        # on input errors. A diagnostic may also precede a fatal signal.
        expected_status = 0 if diagnostic is None else 1
        assert process.returncode == expected_status, output
        if diagnostic is not None:
            assert diagnostic in output, output
        return output


def kokkos_devices(ranks: int) -> int:
    """Share the two allocated GPUs when a CI simulation has more than two ranks."""
    import torch

    visible = torch.cuda.device_count()
    if ranks > 1 and os.environ.get("DEEPMD_KOKKOS_TWO_GPUS_REQUIRED") == "1":
        assert visible >= 2, (
            f"Expected at least two visible CUDA devices, got {visible}"
        )
        return 2
    return min(ranks, visible)


def kokkos_options(
    devices: int, *, suffix: bool = True, newton: bool = False
) -> list[str]:
    """Use host communication on a fixed number of visible GPUs."""
    options = ["-k", "on", "g", str(devices)]
    if suffix:
        options.extend(["-sf", "kk"])
    options.extend(["-pk", "kokkos"])
    if newton:
        # The pair still requests a full list for its own evaluation.
        options.extend(["neigh", "half", "newton", "on", "neigh/thread", "off"])
    else:
        options.extend(["neigh", "full", "newton", "off"])
    return [*options, "comm", "host", "gpu/aware", "off"]


def run_lmp(
    workdir: Path,
    commands: str | list[str],
    *,
    ranks: int = 1,
    kokkos: list[str] | None = None,
    diagnostic: str | None = None,
    timeout: float = 120,
) -> str:
    """Run the installed LAMMPS executable with a rank-shared input file."""
    script = workdir / "in.lmp"
    if isinstance(commands, list):
        commands = "\n".join(commands) + "\n"
    script.write_text(commands)
    command = ["lmp"]
    if kokkos is not None:
        executable = Path(os.environ["DEEPMD_KOKKOS_LMP"])
        assert executable.is_absolute() and executable.is_file(), (
            "Kokkos LAMMPS executable is required"
        )
        command = [str(executable), *kokkos]
    return run_command(
        [*command, "-log", "none", "-in", script.name],
        cwd=workdir,
        ranks=ranks if ranks > 1 else None,
        timeout=timeout,
        diagnostic=diagnostic,
    )


def read_force_dump(path: Path, natoms: int, *, spin: bool = False) -> np.ndarray:
    """Read a single ID-sorted frame of forces and optional magnetic fields."""
    atoms = np.loadtxt(path, skiprows=9, ndmin=2)
    assert atoms.shape == (natoms, 7 if spin else 4), path
    np.testing.assert_array_equal(atoms[:, 0], np.arange(1, natoms + 1))
    assert np.isfinite(atoms[:, 1:]).all(), path
    return atoms[:, 1:]


def run_mpi(
    runner: str,
    ranks: int,
    *args: str | Path,
    timeout: float = 600,
    diagnostic: str | None = None,
) -> None:
    """Execute a package module on each rank, including one-rank reference runs."""
    run_command(
        [
            sys.executable,
            "-m",
            f"tests.integration.lammps.drivers.{runner}",
            *map(str, args),
        ],
        cwd=REPO_ROOT,
        ranks=ranks,
        timeout=timeout,
        diagnostic=diagnostic,
    )


def run_pair(
    data: Path,
    model: Path,
    *,
    nprocs: int = 2,
    processors: str | None = None,
    args: list[str] | None = None,
    runner: str = "graph",
    diagnostic: str | None = None,
    timeout: float = 600,
) -> dict[str, Any]:
    """Run a pair style and check either its numerical output or its diagnostic."""
    grid = processors or f"{nprocs} 1 1"
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "atoms.npz"
        run_mpi(
            runner,
            nprocs,
            data.resolve(),
            model.resolve(),
            output,
            "--processors",
            grid,
            *(args or []),
            timeout=timeout,
            diagnostic=diagnostic,
        )
        if diagnostic is not None:
            return {}
        with np.load(output) as fields:
            return dict(fields)


def run_mpi_model_deviation(
    data_file: Path,
    model_file: Path,
    second_model_file: Path,
    deviation_file: Path,
    *,
    partition: str,
    boundary: str,
    spin: bool = False,
) -> dict[str, np.ndarray]:
    """Run a two-rank ensemble and collect the first member's driving fields."""
    output = deviation_file.with_suffix(".npz")
    run_mpi(
        "deviation",
        2,
        data_file,
        model_file,
        second_model_file,
        deviation_file,
        output,
        "--partition",
        partition,
        "--boundary",
        boundary,
        *(["--spin"] if spin else []),
    )
    with np.load(output) as fields:
        return dict(fields)
