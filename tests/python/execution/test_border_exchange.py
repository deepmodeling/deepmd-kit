# SPDX-License-Identifier: LGPL-3.0-or-later
"""Halo exchange, reverse accumulation and partition-local communication."""

import pytest
import torch

from deepmd.dpmodel.computation import (
    SiteExchange,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.communication import (
    BorderPlan,
    exchange_graph_rows,
    supports_exchange,
)

from ...cases.data.exchange import (
    _self_comm_dict,
)
from ..support.devices import (
    NATIVE_DEVICES,
)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize(
    "local", [pytest.param(False, marks=pytest.mark.native_ci), True]
)
def test_graph_exchange(paired: bool, local: bool) -> None:
    """Each real or virtual ghost returns its gradient to its own site."""
    if local:
        comm = {"owner_index": torch.tensor([0, 1, 1, 0, 1], device=env.DEVICE)}
    else:
        _require_exchange(env.DEVICE.type, compact=False)
        owners = torch.tensor([1, 0, 1], dtype=torch.int32, device="cpu")
        comm = _self_comm_dict(owners, nlocal=2)
    if paired:
        # Owned real, owned virtual, ghost real, ghost virtual.
        pairs = torch.tensor(
            [[0, 2], [1, 3], [4, 7], [5, 8], [6, 9]], device=env.DEVICE
        )
        comm = SiteExchange(comm, pairs)
        source = [0, 1, 2, 3, 1, 0, 1, 3, 2, 3]
    else:
        source = [0, 1, 1, 0, 1]
    # Isolated vacuum references follow the halo and stay on this rank.
    source.extend([len(source), len(source) + 1])
    rows = torch.arange(
        len(source) * 4, dtype=torch.float64, device=env.DEVICE
    ).reshape(-1, 4)
    rows.requires_grad_()
    actual = exchange_graph_rows(rows, comm)
    expected = rows[source]
    torch.testing.assert_close(actual, expected)
    upstream = rows.detach()
    torch.testing.assert_close(
        torch.autograd.grad(actual, rows, upstream),
        torch.autograd.grad(expected, rows, upstream),
    )


def test_exchange_rejects_dense_spin_metadata() -> None:
    with pytest.raises(NotImplementedError, match="dense spin metadata"):
        exchange_graph_rows(torch.zeros(2, 3), {"has_spin": torch.tensor(True)})


def _require_exchange(device: str, *, compact: bool = True) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not supports_exchange(torch.device(device), compact=compact):
        operator = "border_exchange" if compact else "border_op"
        pytest.skip(f"{operator} or its adjoint is unavailable on {device}")


def _border_plan(device: str) -> tuple[BorderPlan, torch.Tensor]:
    """The final swap forwards a halo row received during the first swap."""
    plan = BorderPlan(
        send_nodes=torch.tensor([1, 3, 0, 4], dtype=torch.int32, device=device),
        swaps=torch.tensor(
            [[0, 0, 2, 2, 4], [0, 0, 1, 1, 6], [0, 0, 1, 1, 7]], dtype=torch.int32
        ),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    return plan, torch.tensor([0, 1, 2, 3, 1, 3, 0, 1], device=device)


@pytest.mark.parametrize("device", NATIVE_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_border_exchange_refreshes_halo_rows_and_returns_their_gradient(
    device: str, dtype: torch.dtype
) -> None:
    """Each halo copies its owner, even across two swaps.

    Its gradient returns to the owner and the overwritten input receives zero.
    """
    _require_exchange(device)
    plan, owner = _border_plan(device)
    generator = torch.Generator(device="cpu").manual_seed(5)
    rows = torch.randn(8, 6, generator=generator, dtype=dtype).to(device)
    cotangent = torch.randn(8, 6, generator=generator, dtype=dtype).to(device)
    rows.requires_grad_(True)
    refreshed = plan.exchange(rows)
    (gradient,) = torch.autograd.grad(refreshed, rows, cotangent)
    reference_rows = rows.detach().clone().requires_grad_(True)
    reference = reference_rows[owner]
    (reference_gradient,) = torch.autograd.grad(reference, reference_rows, cotangent)
    torch.testing.assert_close(refreshed, reference, rtol=0, atol=0)
    torch.testing.assert_close(gradient, reference_gradient)
    assert bool((gradient[4:] == 0).all())


@pytest.mark.parametrize("device", NATIVE_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prepared_border_forwards_only_demanded_images(
    device: str, dtype: torch.dtype
) -> None:
    """A corner image needs both intermediate ghosts in earlier swaps."""
    _require_exchange(device)
    send = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device=device)
    table = torch.tensor(
        [[0, 0, 2, 2, 2], [0, 0, 2, 2, 4], [0, 0, 2, 2, 6]], dtype=torch.int32
    )
    comm = torch.zeros(1, dtype=torch.int64)
    needed = torch.zeros(8, dtype=torch.int32, device=device)
    rows = torch.arange(8 * 37, dtype=dtype, device=device).reshape(8, 37)
    previous = None
    for owner in (0, 1):
        # The storage of both the send list and the mask survives a rebuild.
        needed.zero_()
        needed[6 + owner] = 1
        swaps, nccl = torch.ops.deepmd.prepare_border_exchange(
            send, table, comm, 8, needed, previous, False
        )
        assert not nccl
        plan = BorderPlan(send_nodes=send, swaps=swaps.detach(), communicator=comm)
        source = rows.clone().requires_grad_()
        result = plan.exchange(source)
        expected = rows.clone()
        expected[2 + owner :: 2] = rows[owner]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        # Every untouched image retains its incoming gradient. The two
        # forwarded images and the requested corner contribute to the owner.
        weights = (rows + 1).requires_grad_()
        (gradient,) = torch.autograd.grad(result, source, weights, create_graph=True)
        expected_gradient = weights.clone()
        expected_gradient[owner] += weights[2 + owner :: 2].sum(dim=0)
        expected_gradient[2 + owner :: 2] = 0
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
        (adjoint,) = torch.autograd.grad(gradient, weights, rows)
        torch.testing.assert_close(adjoint, expected, rtol=0, atol=0)
        # A copy contains the original table without its pruned schedule.
        copied = BorderPlan(send_nodes=send, swaps=swaps.clone(), communicator=comm)
        torch.testing.assert_close(copied.exchange(rows), rows[:2].repeat(4, 1))
        previous = swaps
    torch.testing.assert_close(send, torch.arange(6, dtype=torch.int32, device=device))


@pytest.mark.parametrize("device", NATIVE_DEVICES)
def test_border_repeated_indices_and_reverse_order(device: str) -> None:
    """Duplicates require reduction and overlapping swaps add in reverse order."""
    _require_exchange(device)
    send = torch.tensor([0, 1, 0, 0, 1, 1], dtype=torch.int32, device=device)
    table = torch.tensor(
        [[0, 0, 4, 4, 2], [0, 0, 1, 1, 6], [0, 0, 1, 1, 7]], dtype=torch.int32
    )
    comm = torch.zeros(1, dtype=torch.int64)
    # Row zero requires stable additions within a swap. Row one requires
    # descending swap order. Reordering either sum loses its small term.
    cotangent = torch.tensor(
        [0, 0, 2**26, 1, -(2**26), 3, -(2**26), 2**26],
        dtype=torch.float32,
        device=device,
    )[:, None].expand(-1, 513)
    prepared, _ = torch.ops.deepmd.prepare_border_exchange(
        send, table, comm, 8, None, None, False
    )
    expected = torch.zeros_like(cotangent)
    expected[0] = 3
    expected[1] = 1
    for swaps in (table, prepared):
        plan = BorderPlan(send_nodes=send, swaps=swaps, communicator=comm)
        source = torch.zeros_like(cotangent, requires_grad=True)
        (gradient,) = torch.autograd.grad(plan.exchange(source), source, cotangent)
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)

    # The host pointer layout borrows separate send lists and leaves the
    # vacuum reference row outside the exchanged prefix.
    indices = send.cpu()
    pointers = torch.tensor([part.data_ptr() for part in indices.split([4, 1, 1])])
    reference = torch.full_like(cotangent[:1], 7)
    gradient = torch.ops.deepmd_export.border_op_backward(
        pointers,
        *table[:, :4].unbind(1),
        torch.cat([cotangent, reference]),
        comm,
        torch.tensor(2, dtype=torch.int32),
        torch.tensor(6, dtype=torch.int32),
    )
    torch.testing.assert_close(
        gradient, torch.cat([expected, reference]), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", NATIVE_DEVICES)
@pytest.mark.parametrize("paired", [False, True])
def test_force_return_marks_saved_fields(device: str, paired: bool) -> None:
    """In-place force return invalidates each field saved for backward."""
    _require_exchange(device)
    plan, owner = _border_plan(device)
    rows = torch.arange(24, dtype=torch.float64, device=device).reshape(8, 3)
    fields = [rows.clone().requires_grad_() for _ in range(2 if paired else 1)]
    losses = [field.square().sum() for field in fields]
    op = torch.ops.deepmd.border_accumulate_
    fold = op.fields if paired else op
    with torch.no_grad():
        fold(*fields, plan.send_nodes, plan.swaps, plan.communicator)
    expected = rows.new_zeros(4, 3).index_add_(0, owner, rows)
    for loss, field in zip(losses, fields, strict=True):
        torch.testing.assert_close(field[:4], expected)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(loss, field)


@pytest.mark.native_cpu_ci
def test_local_exchange_guards() -> None:
    """An empty remote swap is local, while a half-self swap has no peer."""
    _require_exchange("cpu")
    zero_comm = torch.zeros(1, dtype=torch.int64)

    # An empty swap with non-zero partner ranks must stay local during pruning.
    prepared, nccl = torch.ops.deepmd.prepare_border_exchange(
        torch.zeros(0, dtype=torch.int32),
        torch.tensor([[1, 1, 0, 0, 4]], dtype=torch.int32),
        zero_comm,
        4,
        torch.ones(4, dtype=torch.int32),
        None,
        False,
    )
    assert not nccl
    assert prepared.shape == (1, 5)
    local = BorderPlan.single_domain(torch.device("cpu"))
    wrong = torch.ones_like(zero_comm)
    with pytest.raises(RuntimeError, match="without MPI"):
        torch.ops.deepmd.prepare_border_exchange(
            local.send_nodes, local.swaps, wrong, 4, None, None, False
        )
    for swaps in (local.swaps, prepared):
        with pytest.raises(RuntimeError, match="without MPI"):
            torch.ops.deepmd.border_exchange(
                torch.zeros(4, 1), local.send_nodes, swaps, wrong
            )

    # A half-self swap cannot match a peer in either direction.
    with pytest.raises(RuntimeError, match="border_exchange: self swap"):
        torch.ops.deepmd.prepare_border_exchange(
            torch.arange(2, dtype=torch.int32),
            torch.tensor([[0, 1, 2, 0, 4]], dtype=torch.int32),
            zero_comm,
            4,
            None,
            None,
            False,
        )


@pytest.mark.native_cpu_ci
def test_border_op_rejects_invalid_swaps() -> None:
    """The host layout requires valid partners and consecutive ghost rows."""
    _require_exchange("cpu", compact=False)
    zero_comm = torch.zeros(1, dtype=torch.int64)
    send_idx = torch.tensor([0], dtype=torch.int32)
    empty_idx = torch.empty(0, dtype=torch.int32)
    rows = torch.arange(9, dtype=torch.float64).reshape(3, 3)
    # With two owners and no swaps, the final row may be an isolated
    # reference, but cannot be a ghost in either exchange direction.
    empty = (empty_idx.long(), empty_idx, empty_idx, empty_idx, empty_idx)
    owned = torch.tensor(2, dtype=torch.int32)
    for op in (
        torch.ops.deepmd_export.border_op,
        torch.ops.deepmd_export.border_op_backward,
    ):
        result = op(*empty, rows, zero_comm, owned, owned.new_tensor(0))
        torch.testing.assert_close(result, rows)
        with pytest.raises(RuntimeError, match="cover all ghost rows"):
            op(*empty, rows, zero_comm, owned, owned.new_tensor(1))

    for send_ptr, sp, rp, sn, rn, nl, ng in (
        (send_idx.data_ptr(), 1, 1, 1, 1, 1, 1),
        (empty_idx.data_ptr(), 0, 1, 0, 1, 1, 1),
        (send_idx.data_ptr(), 0, 0, 1, 2, 0, 2),
        (send_idx.data_ptr(), 0, 0, 1, 1, 1, 2),
        (send_idx.data_ptr(), 0, 0, 1, 1, 0, 1),
        (0, 0, 0, 1, 1, 1, 1),
    ):
        with pytest.raises(RuntimeError, match="border_op"):
            torch.ops.deepmd_export.border_op(
                torch.tensor([send_ptr], dtype=torch.int64),
                torch.tensor([sp], dtype=torch.int32),
                torch.tensor([rp], dtype=torch.int32),
                torch.tensor([sn], dtype=torch.int32),
                torch.tensor([rn], dtype=torch.int32),
                rows,
                zero_comm,
                torch.tensor(nl, dtype=torch.int32),
                torch.tensor(ng, dtype=torch.int32),
            )
