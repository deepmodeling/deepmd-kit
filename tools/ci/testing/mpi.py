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

from tools.ci.testing import (
    shards,
)


class _Selection:
    """Require every rank to run the same ordered cases."""

    def __init__(self, comm: Any) -> None:
        self.comm = comm

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        cases = tuple(item.nodeid for item in session.items)
        selections = self.comm.allgather(cases)
        if len(set(selections)) != 1:
            raise pytest.UsageError(
                f"MPI ranks collected different tests: {selections}"
            )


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

    if gpu and not torch.distributed.is_nccl_available():
        raise RuntimeError("the CUDA exchange requires NCCL")
    libraries = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if Path(line.split()[-1]).name.startswith("libmpi")
    }
    prefix = (Path(os.environ["MPI_HOME"]) / "lib").resolve()
    if not libraries or any(lib.parent != prefix for lib in libraries):
        raise RuntimeError(f"expected MPI libraries under {prefix}, got {libraries}")

    if gpu:
        probe = torch.ones(1, device="cuda")
        torch.cuda.synchronize()
        assert probe.device.index == local.rank, (world.rank, probe.device, local.rank)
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

    # One collective counts as one logical test. The root report supplies
    # its duration and the other ranks retain independent phase records.
    evidence = Path("evidence")
    if world.rank:
        evidence /= f"rank-{world.rank}"
    return shards.main(
        [
            "test",
            "--plan",
            "plan.json",
            "--target",
            os.environ["TARGET"],
            "--artifact",
            os.environ["WHEEL"],
            "--suite",
            "mpi",
            "--output",
            str(evidence),
        ],
        plugins=(_Selection(world),),
    )


if __name__ == "__main__":
    raise SystemExit(main())
