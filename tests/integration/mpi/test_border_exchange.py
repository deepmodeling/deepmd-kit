# SPDX-License-Identifier: LGPL-3.0-or-later
"""Forward and reverse exchanges across MPI partitions."""

import ctypes
from types import (
    ModuleType,
)

import pytest
import torch

from deepmd.execution.runtime.communication import (
    BorderPlan,
    supports_exchange,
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
    ("backend", "capture"),
    [
        pytest.param("cpu", False, marks=pytest.mark.mpi_cpu, id="mpi-cpu"),
        pytest.param("cuda", False, marks=pytest.mark.mpi_cuda, id="mpi-cuda"),
        pytest.param("cuda", True, marks=pytest.mark.mpi_cuda, id="nccl-replay"),
    ],
)
def test_partition_border_on_empty_and_ghost_only_ranks(
    backend: str, capture: bool
) -> None:
    """A ghost-only intermediary forwards demand while an empty rank stays idle."""
    device = torch.device(backend)
    mpi = _require_mpi(supports_exchange(device, compact=True), ranks=4)
    world = mpi.COMM_WORLD
    if device.type == "cuda":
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
    # Every reverse row and component is distinct and exactly representable.
    adjoint = payload + 1
    returned_force = adjoint[:, :3]
    cotangent = torch.zeros_like(rows)
    expected_gradient = torch.zeros_like(rows)
    force = torch.zeros((nodes, 3), dtype=torch.float64, device=device)
    if rank == 0:
        rows[1:] = payload
        expected_gradient[1:] = adjoint
        force[1:] = 2**-31
    if rank == 2:
        mask[1:] = 1
        # Row zero was never overwritten and keeps its local derivative.
        cotangent[0] = expected_gradient[0] = -1
        cotangent[1:] = adjoint
        force[1:] = returned_force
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
            torch.testing.assert_close(
                folded[1:], scale * returned_force + force[1:], rtol=0, atol=0
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    previous = None
    for generation in range(3):
        prepared, capable = ops.prepare_border_exchange(
            send, table, communicator, nodes, mask, previous, capture
        )
        plan = BorderPlan(send_nodes=send, swaps=prepared, communicator=communicator)
        previous = prepared
        check(evaluate(plan))
        if not capture:
            break
        if generation == 0 and not capable:
            partition.Free()
            pytest.skip("NCCL capture requires an NCCL build and distinct GPUs")
        assert capable, "NCCL capability changed across border generations"
        activation = ops.activate_border_transport(prepared)
        assert activation, "Failed to activate the NCCL border transport"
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
                        cotangent[0] = -scale
                        cotangent[1:] = adjoint * scale
                        force[1:] = returned_force * scale
                    graph.replay()
                    check(outputs, scale)
                graph.reset()
        partition.Barrier()
        ops.select_border_transport(prepared, False, settled=generation == 1)
        check(evaluate(plan))
    partition.Free()


@pytest.mark.mpi_cpu
def test_partition_validates_border_before_exchange() -> None:
    """The partition rejects a bad mask, a short packet and a stale plan."""
    mpi = _require_mpi(supports_exchange(torch.device("cpu"), compact=True))
    world = mpi.COMM_WORLD
    rank = world.rank
    table = torch.tensor(
        [[(rank + 1) % world.size, (rank - 1) % world.size, 2, 2, 2]],
        dtype=torch.int32,
    )
    send = torch.arange(2, dtype=torch.int32)
    comm = torch.tensor([mpi._addressof(world)], dtype=torch.int64)
    ops = torch.ops.deepmd
    mask = torch.ones(3 if rank == 1 else 4, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="prepare_border_exchange"):
        ops.prepare_border_exchange(send, table, comm, 4, mask, None, False)
    for sent in (1, 0):
        short = table.clone()
        if rank == 1:
            short[0, 2] = sent
        with pytest.raises(RuntimeError, match="prepare_border_exchange"):
            ops.prepare_border_exchange(send, short, comm, 4, None, None, False)

    swaps, _ = ops.prepare_border_exchange(send, table, comm, 4, None, None, False)
    other = world.Dup()
    try:
        wrong = torch.tensor([mpi._addressof(other)], dtype=torch.int64)
        with pytest.raises(RuntimeError, match="different partition"):
            ops.border_exchange(torch.zeros(4, 1), send, swaps, wrong)
    finally:
        other.Free()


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
