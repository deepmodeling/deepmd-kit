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


def run_mpi(
    runner: str,
    ranks: int,
    *args: str | Path,
    timeout: float = 600,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Stop the entire MPI process group on timeout, including ranks with open pipes."""
    script = Path(__file__).with_name(runner)
    command = ["mpirun", "-n", str(ranks), sys.executable, str(script), *map(str, args)]
    with subprocess.Popen(
        command,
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
            pytest.fail(f"{runner} exceeded {timeout:g} seconds\n{output}")
        if check:
            assert process.returncode == 0, output
        return subprocess.CompletedProcess(command, process.returncode, output)


def run_pair(
    data: Path,
    model: Path,
    *,
    nprocs: int = 2,
    processors: str | None = None,
    args: list[str] | None = None,
    runner: str = "run_mpi_graph.py",
    diagnostic: str | None = None,
    timeout: float = 600,
) -> dict[str, Any]:
    """Run a pair style and check either its numerical output or its diagnostic."""
    grid = processors or f"{nprocs} 1 1"
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "atoms.npz"
        result = run_mpi(
            runner,
            nprocs,
            data.resolve(),
            model.resolve(),
            output,
            "--processors",
            grid,
            *(args or []),
            timeout=timeout,
            check=diagnostic is None,
        )
        if diagnostic is not None:
            assert result.returncode != 0, result.stdout
            assert diagnostic in result.stdout, result.stdout
            return {}
        with np.load(output) as fields:
            return dict(fields)


def run_mpi_model_deviation(
    data_file: Path,
    model_file: Path,
    second_model_file: Path,
    deviation_file: Path,
    *,
    extra_args: list[str],
) -> float:
    """Run a two-rank model deviation and return the driving model energy."""
    output = deviation_file.with_suffix(".energy")
    run_mpi(
        "run_mpi_deviation.py",
        2,
        data_file,
        model_file,
        second_model_file,
        deviation_file,
        output,
        *extra_args,
    )
    return float(output.read_text())
