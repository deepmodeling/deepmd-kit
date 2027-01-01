# SPDX-License-Identifier: LGPL-3.0-or-later
"""Observe the public CUDA calls made by an installed LAMMPS plugin."""

import os
import subprocess
from dataclasses import (
    dataclass,
    field,
)
from functools import (
    cache,
)
from pathlib import (
    Path,
)

import pytest


@dataclass(frozen=True)
class Submission:
    device: int
    owned: int
    rows: int
    edges: int
    generation: int
    status: int
    launches: int = field(compare=False)


@cache
def _build_observer(build: Path) -> Path:
    """Build the observer with the headers from the plugin's installed SDK."""
    plugin = Path(os.environ["LAMMPS_PLUGIN_PATH"]) / "dpplugin.so"
    libraries = subprocess.check_output(["ldd", plugin], text=True)
    (sdk,) = [
        Path(line.split()[2]).parent.parent
        for line in libraries.splitlines()
        if line.strip().startswith("libdeepmd.so =>")
    ]
    host = Path(os.environ["DEEPMD_KOKKOS_LMP"]).parent
    subprocess.run(
        [
            "cmake",
            "-S",
            Path(__file__).parent,
            "-B",
            build,
            f"-DSDK={sdk}",
            f"-DLAMMPS_DIR={host}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", build], check=True)
    return build / "libsubmissions.so"


def observe_submissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preload the observer in the test's subprocesses only."""
    observer = _build_observer(tmp_path.parent / "observer")
    monkeypatch.setenv("DEEPMD_TEST_SUBMISSIONS", str(tmp_path))
    monkeypatch.setenv("LD_PRELOAD", str(observer), prepend=os.pathsep)


def submissions(rank: int) -> list[Submission]:
    path = Path(os.environ["DEEPMD_TEST_SUBMISSIONS"]) / str(rank)
    calls = [
        Submission(*map(int, line.split())) for line in path.read_text().splitlines()
    ]
    assert calls and all(call.status == 0 for call in calls), calls
    return calls
