# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise border exchange with real partitions and one device per local rank."""

import os
import sys
from pathlib import (
    Path,
)

import pytest
from check_reports import (
    check,
)
from mpi4py import (
    MPI,
)


def main() -> int:
    world = MPI.COMM_WORLD
    if world.size != 4 or world.allgather(world.rank) != list(range(4)):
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

    from deepmd.execution.runtime import (
        cxx_op,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    if not cxx_op.has_op(
        "border_op", DEVICE, namespace="deepmd_export", allow_composite=False
    ) or not bool(torch.ops.deepmd.enable_mpi()):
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
    suite = root / "tests/python/geometry/topology/test_canonical_graph.py"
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

    tests = [f"{suite}::test_partition_border_on_empty_and_ghost_only_ranks[{gpu}]"]
    if not gpu:
        tests.append(f"{suite}::test_partition_rejects_one_invalid_border_mask")
    report = root / f"build/reports/mpi-{world.rank}.xml"
    status = pytest.main(
        ["-q", "-rs", "-p", "no:cacheprovider", f"--junitxml={report}", *tests]
    )
    if status == 0:
        check(report, count=len(tests), strict=True)
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
