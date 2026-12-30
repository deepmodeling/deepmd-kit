# SPDX-License-Identifier: LGPL-3.0-or-later
"""Forward and reverse exchanges across MPI partitions."""

import ctypes
from types import (
    ModuleType,
)

import pytest
import torch

from deepmd.execution.geometry.communication import (
    BorderPlan,
    supports_exchange,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)

pytestmark = pytest.mark.mpi


def _require_mpi(available: bool, *, ranks: int = 2) -> ModuleType:
    if not available or not bool(torch.ops.deepmd.enable_mpi()):
        pytest.skip("The requested MPI operator is unavailable")
    mpi = pytest.importorskip("mpi4py.MPI")
    if mpi.COMM_WORLD.size < ranks:
        pytest.skip(f"Run with at least {ranks} MPI ranks")
    return mpi


@pytest.mark.parametrize(
    "accelerator",
    [
        pytest.param(False, marks=pytest.mark.mpi_cpu),
        pytest.param(True, marks=pytest.mark.mpi_cuda),
    ],
)
def test_partition_border_on_empty_and_ghost_only_ranks(accelerator: bool) -> None:
    """A ghost-only intermediary forwards demand while an empty rank stays idle."""
    device = torch.device("cuda" if accelerator else "cpu")
    mpi = _require_mpi(supports_exchange(device, compact=True), ranks=4)
    world = mpi.COMM_WORLD
    if accelerator:
        local = world.Split_type(mpi.COMM_TYPE_SHARED)
        available = torch.cuda.device_count() >= local.size
        device = torch.device("cuda", local.rank)
        local.Free()
        if not world.allreduce(available, op=mpi.LAND):
            pytest.skip("requires one CUDA device per local rank")

    # Reverse the partition rank order so accidentally using MPI_COMM_WORLD
    # cannot deliver the expected owner. Rank 2 requests all but the first
    # row through rank 1. The resulting 256 rows exceed 512 KiB for the
    # wide features and fit a direct peer write for the FP64 forces.
    partition = world.Split(0, -world.rank)
    rank = partition.rank
    size = partition.size
    count = 257
    nodes = count if rank < 3 else 0
    send = torch.arange(count if rank < 2 else 0, dtype=torch.int32, device=device)
    first = count if rank == 0 else 0
    swaps = []
    for i in range(2):
        sent = count if rank == i else 0
        received = count if rank == i + 1 else 0
        swaps.append([(rank + 1) % size, (rank - 1) % size, sent, received, first])
        first += received
    table = torch.tensor(swaps, dtype=torch.int32)
    communicator = torch.tensor([mpi._addressof(partition)], dtype=torch.int64)
    mask = torch.zeros(nodes, dtype=torch.int32, device=device)
    rows = torch.full((nodes, 513), float(rank), device=device)
    payload = torch.arange((count - 1) * 513, device=device).view(-1, 513)
    cotangent = torch.zeros_like(rows)
    expected_gradient = torch.zeros_like(rows)
    force = torch.zeros((nodes, 3), dtype=torch.float64, device=device)
    if rank == 0:
        rows[1:] = payload
        expected_gradient[1:] = 1
        force[1:] = 2**-31
    if rank == 2:
        mask[1:] = 1
        cotangent[1:] = 1
        force[1:] = 1
    rows.requires_grad_(True)
    ops = torch.ops.deepmd

    def evaluate(plan: BorderPlan) -> tuple[torch.Tensor, ...]:
        result = plan.exchange(rows)
        (gradient,) = torch.autograd.grad(result, rows, cotangent)
        folded = force.clone()
        ops.border_accumulate_(folded, send, plan.swaps, communicator)
        return result.detach(), gradient, folded

    def check(outputs: tuple[torch.Tensor, ...], scale: int = 1) -> None:
        result, gradient, folded = outputs
        expected = rows.detach().clone()
        if rank in (1, 2):
            expected[1:] = payload * scale
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(gradient, expected_gradient * scale, rtol=0, atol=0)
        if rank == 0:
            torch.testing.assert_close(folded[1:], scale + force[1:], rtol=0, atol=0)
        if accelerator:
            torch.cuda.synchronize(device)

    previous = None
    for generation in range(3):
        prepared, capable = ops.prepare_border_exchange(
            send, table, communicator, nodes, mask, previous, True
        )
        plan = BorderPlan(send_nodes=send, swaps=prepared, communicator=communicator)
        previous = prepared
        check(evaluate(plan))
        if not capable:
            break
        activation = ops.activate_border_transport(prepared)
        if not activation:
            break
        # Only the middle generation can reuse warm registered packets.
        if activation == 1:
            check(evaluate(plan))
        else:
            assert activation == 2 and generation == 1
        if nodes:
            with torch.cuda.device(device):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    outputs = evaluate(plan)
                # Each replay must overwrite both directions of the warm packet.
                for scale in (2, 1):
                    if rank == 0:
                        rows.detach()[1:] = payload * scale
                    if rank == 2:
                        cotangent[1:] = scale
                        force[1:] = scale
                    graph.replay()
                    check(outputs, scale)
                graph.reset()
        partition.Barrier()
        ops.select_border_transport(prepared, False, settled=generation == 1)
        check(evaluate(plan))
    partition.Free()


@pytest.mark.mpi_cpu
def test_partition_rejects_one_invalid_border_mask() -> None:
    """A local input error must reach all ranks before demand propagation."""
    mpi = _require_mpi(supports_exchange(torch.device("cpu"), compact=True))
    world = mpi.COMM_WORLD
    rank = world.rank
    table = torch.tensor(
        [[(rank + 1) % world.size, (rank - 1) % world.size, 2, 2, 2]],
        dtype=torch.int32,
    )
    mask = torch.ones(3 if rank == 1 else 4, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="prepare_border_exchange"):
        torch.ops.deepmd.prepare_border_exchange(
            torch.arange(2, dtype=torch.int32),
            table,
            torch.tensor([mpi._addressof(world)], dtype=torch.int64),
            4,
            mask,
            None,
            False,
        )


def _mpi_comm_value(mpi: object, comm: object) -> torch.Tensor:
    """Pack a native MPI_Comm handle by value into a host int64 slot."""
    slot = ctypes.c_int64(0)
    ctypes.memmove(ctypes.byref(slot), mpi._addressof(comm), mpi._sizeof(comm))
    return torch.tensor([slot.value], dtype=torch.int64)


@pytest.mark.mpi_cpu
def test_border_op_asymmetric_mpi_and_self_swap() -> None:
    """Asymmetric receive-only swaps with sendproc==rank and mixed self swaps match their adjoint."""
    mpi = _require_mpi(supports_exchange(torch.device("cpu"), compact=False))
    world = mpi.COMM_WORLD
    rank = world.rank
    comm_val = _mpi_comm_value(mpi, world)

    if rank == 0:
        send0 = torch.tensor([0, 1], dtype=torch.int32)
        send1 = torch.tensor([1], dtype=torch.int32)
        send_proc = torch.tensor([1, 0], dtype=torch.int32)
        recv_proc = torch.tensor([0, 0], dtype=torch.int32)
        send_num = torch.tensor([2, 1], dtype=torch.int32)
        recv_num = torch.tensor([0, 1], dtype=torch.int32)
        nlocal, nghost = 2, 1
        rows = torch.tensor(
            [[10.0, 11.0], [20.0, 21.0], [0.0, 0.0]], dtype=torch.float64
        )
        expected_fwd = torch.tensor(
            [[10.0, 11.0], [20.0, 21.0], [20.0, 21.0]], dtype=torch.float64
        )
        grad = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
        expected_bwd = torch.tensor(
            [[10.0, 12.0], [32.0, 36.0], [0.0, 0.0]], dtype=torch.float64
        )
    elif rank == 1:
        send0 = torch.empty(0, dtype=torch.int32)
        send1 = torch.tensor([2], dtype=torch.int32)
        send_proc = torch.tensor([1, 1], dtype=torch.int32)
        recv_proc = torch.tensor([0, 1], dtype=torch.int32)
        send_num = torch.tensor([0, 1], dtype=torch.int32)
        recv_num = torch.tensor([2, 1], dtype=torch.int32)
        nlocal, nghost = 1, 3
        rows = torch.tensor(
            [[30.0, 31.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64
        )
        expected_fwd = torch.tensor(
            [[30.0, 31.0], [10.0, 11.0], [20.0, 21.0], [20.0, 21.0]],
            dtype=torch.float64,
        )
        grad = torch.tensor(
            [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0], [13.0, 14.0]],
            dtype=torch.float64,
        )
        expected_bwd = torch.tensor(
            [[7.0, 8.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64
        )
    else:
        send0 = torch.empty(0, dtype=torch.int32)
        send1 = torch.empty(0, dtype=torch.int32)
        send_proc = torch.tensor([0, 0], dtype=torch.int32)
        recv_proc = torch.tensor([0, 0], dtype=torch.int32)
        send_num = torch.tensor([0, 0], dtype=torch.int32)
        recv_num = torch.tensor([0, 0], dtype=torch.int32)
        nlocal, nghost = 1, 0
        rows = torch.tensor([[float(rank), float(rank) + 1.0]], dtype=torch.float64)
        expected_fwd = rows.clone()
        grad = rows.clone()
        expected_bwd = rows.clone()

    send_list = torch.tensor([send0.data_ptr(), send1.data_ptr()], dtype=torch.int64)
    nloc_t = torch.tensor(nlocal, dtype=torch.int32)
    nghost_t = torch.tensor(nghost, dtype=torch.int32)
    plan = send_list, send_proc, recv_proc, send_num, recv_num
    partition = comm_val, nloc_t, nghost_t
    actual_fwd = torch.ops.deepmd_export.border_op(*plan, rows, *partition)
    torch.testing.assert_close(actual_fwd, expected_fwd, rtol=0, atol=0)
    actual_bwd = torch.ops.deepmd_export.border_op_backward(*plan, grad, *partition)
    torch.testing.assert_close(actual_bwd, expected_bwd, rtol=0, atol=0)

    # Rank 1 cannot forward the row being received in the same swap.
    if rank == 1:
        send1.fill_(nlocal + nghost - 1)
    with pytest.raises(RuntimeError, match="border_op"):
        torch.ops.deepmd_export.border_op(*plan, rows, *partition)


@pytest.mark.mpi_cpu
def test_allreduce_min_int_rejects_asymmetric_invalid_value() -> None:
    """An invalid scalar on one rank fails every rank without collective deadlock."""
    mpi = _require_mpi(has_op("allreduce_min_int", namespace="deepmd_export"))
    world = mpi.COMM_WORLD
    comm_val = _mpi_comm_value(mpi, world)
    local = torch.tensor([world.rank + 3], dtype=torch.int64)
    torch.testing.assert_close(
        torch.ops.deepmd_export.allreduce_min_int(local, comm_val),
        torch.tensor([3], dtype=torch.int64),
    )
    bad = torch.empty(0, dtype=torch.int64) if world.rank == 1 else local
    with pytest.raises(RuntimeError, match="allreduce_min_int"):
        torch.ops.deepmd_export.allreduce_min_int(bad, comm_val)
