# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise MPI-marked Python tests with real partitions and one device per rank."""

from __future__ import (
    annotations,
)

import os
import sys
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import pytest
from check_reports import (
    check,
)


class _Selection:
    """Require every rank to run the same ordered cases."""

    def __init__(self, comm: Any) -> None:
        self.comm = comm
        self.count = 0

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        cases = tuple(item.nodeid for item in session.items)
        selections = self.comm.allgather(cases)
        if len(set(selections)) != 1:
            raise pytest.UsageError(
                f"MPI ranks collected different tests: {selections}"
            )
        self.count = len(cases)


def main() -> int:
    from mpi4py import (
        MPI,
    )

    world = MPI.COMM_WORLD
    if world.size != 4:
        raise RuntimeError(f"expected four MPI ranks, got {world.size}")
    local = world.Split_type(MPI.COMM_TYPE_SHARED)
    os.environ["LOCAL_RANK"] = str(local.rank)

    import torch

    # Validate the full placement before a rank resolves its execution device.
    gpu = os.environ["DEVICE"] == "cuda"
    if gpu:
        if not world.allreduce(torch.cuda.device_count() >= local.size, op=MPI.LAND):
            raise RuntimeError("border exchange requires one GPU per local rank")
        torch.cuda.set_device(local.rank)

    from deepmd.execution.runtime.cxx_op import (
        ENABLE_CUSTOMIZED_OP,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    if not ENABLE_CUSTOMIZED_OP or not bool(torch.ops.deepmd.enable_mpi()):
        raise RuntimeError(f"the installed operators lack MPI support on {DEVICE}")
    libraries = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if Path(line.split()[-1]).name.startswith("libmpi")
    }
    prefix = (Path(os.environ["MPI_HOME"]) / "lib").resolve()
    if not libraries or any(lib.parent != prefix for lib in libraries):
        raise RuntimeError(f"expected MPI libraries under {prefix}, got {libraries}")

    root = Path(__file__).resolve().parents[2]
    if gpu:
        probe = torch.ones(1, device="cuda")
        torch.cuda.synchronize()
        assert probe.device == DEVICE, (world.rank, probe.device, DEVICE)
        uuid = str(torch.cuda.get_device_properties(probe.device).uuid)
        placements = world.allgather((world.rank, probe.device.index, uuid))
        if len({device for _, _, device in placements}) != world.size:
            raise RuntimeError(f"ranks share a CUDA device: {placements}")
        if world.rank == 0:
            sys.stdout.write(f"MPI rank, device and UUID: {placements}\n")
    local.Free()
    if world.rank == 0:
        version = MPI.Get_library_version().rstrip("\x00")
        sys.stdout.write(f"{version} {libraries}\n")

    markers = "mpi and mpi_cuda" if gpu else "mpi and mpi_cpu"
    report = root / f"build/reports/mpi-{world.rank}.xml"
    selection = _Selection(world)
    status = pytest.main(
        [
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            f"--junitxml={report}",
            "-m",
            markers,
            str(root / "tests/integration/mpi"),
        ],
        plugins=[selection],
    )
    if status == 0:
        check(report, count=selection.count, strict=True)
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
