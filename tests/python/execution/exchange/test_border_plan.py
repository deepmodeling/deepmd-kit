# SPDX-License-Identifier: LGPL-3.0-or-later
"""Halo exchange, reverse accumulation and partition-local communication."""

import pytest
import torch

from deepmd.dpmodel.composition.evaluation.computation import (
    SiteExchange,
)
from deepmd.execution.exchange.local import (
    BorderPlan,
    HostExchange,
    ensure_border_exchange_registered,
    supports_exchange,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from tests.python.execution.graph_inputs.border_plans import (
    self_exchange,
)
from tests.support.pytest.targets import (
    NATIVE_DEVICES,
)


@pytest.mark.native_ci
def test_border_inputs_without_ghosts() -> None:
    """The empty exchange is an identity for values and their gradients."""
    plan = BorderPlan.single_domain(DEVICE)
    rows = torch.arange(12, dtype=torch.float64, device=DEVICE).reshape(4, 3)
    rows.requires_grad_()
    result = plan.exchange(rows)
    torch.testing.assert_close(result, rows)
    derivative = torch.autograd.grad(result.square().sum(), rows)[0]
    torch.testing.assert_close(derivative, 2 * rows)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize(
    "local", [pytest.param(False, marks=pytest.mark.native_ci), True]
)
def test_graph_exchange(paired: bool, local: bool) -> None:
    """Each real or virtual ghost returns its gradient to its own site."""
    if local:
        owners = torch.tensor([0, 1, 1, 0, 1], device=env.DEVICE)
        comm = HostExchange({"owner_index": owners})
    else:
        _require_exchange(env.DEVICE.type)
        owners = torch.tensor([1, 0, 1], dtype=torch.int32, device=env.DEVICE)
        comm = self_exchange(owners, nlocal=2)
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
    if local or paired:
        actual = comm.exchange(rows)
    else:
        actual = torch.cat((comm.exchange(rows[:-2]), rows[-2:]))
    expected = rows[source]
    torch.testing.assert_close(actual, expected)
    upstream = rows.detach()
    torch.testing.assert_close(
        torch.autograd.grad(actual, rows, upstream),
        torch.autograd.grad(expected, rows, upstream),
    )


def test_exchange_rejects_dense_spin_metadata() -> None:
    with pytest.raises(NotImplementedError, match="dense spin metadata"):
        HostExchange({"has_spin": torch.tensor(True)})


def _require_exchange(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not supports_exchange(torch.device(device)):
        pytest.skip(f"border_exchange or its adjoint is unavailable on {device}")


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
    for owner in (0, 1):
        # The storage of both the send list and the mask survives a rebuild.
        needed.zero_()
        needed[6 + owner] = 1
        swaps = torch.ops.deepmd.prepare_border_exchange(send, table, comm, 8, needed)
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
    prepared = torch.ops.deepmd.prepare_border_exchange(send, table, comm, 8, None)
    expected = torch.zeros_like(cotangent)
    expected[0] = 3
    expected[1] = 1
    for swaps in (table, prepared):
        plan = BorderPlan(send_nodes=send, swaps=swaps, communicator=comm)
        source = torch.zeros_like(cotangent, requires_grad=True)
        (gradient,) = torch.autograd.grad(plan.exchange(source), source, cotangent)
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", NATIVE_DEVICES)
@pytest.mark.parametrize("paired", [False, True])
def test_force_return_marks_saved_fields(device: str, paired: bool) -> None:
    """In-place force return invalidates each field saved for backward."""
    _require_exchange(device)
    plan, owner = _border_plan(device)
    rows = torch.arange(24, dtype=torch.float64, device=device).reshape(8, 3)
    original = [rows, -2 * rows.flip(1) - 1] if paired else [rows]
    fields = [values.clone().requires_grad_() for values in original]
    losses = [field.square().sum() for field in fields]
    op = torch.ops.deepmd.border_accumulate_
    fold = op.fields if paired else op
    with torch.no_grad():
        fold(*fields, plan.send_nodes, plan.swaps, plan.communicator)
    for loss, field, values in zip(losses, fields, original, strict=True):
        expected = rows.new_zeros(4, 3).index_add_(0, owner, values)
        torch.testing.assert_close(field[:4], expected)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(loss, field)


@pytest.mark.native_cpu_ci
def test_local_exchange_guards() -> None:
    """An empty remote swap is local, while a half-self swap has no peer."""
    _require_exchange("cpu")
    zero_comm = torch.zeros(1, dtype=torch.int64)

    # An empty swap with non-zero partner ranks must stay local during pruning.
    prepared = torch.ops.deepmd.prepare_border_exchange(
        torch.zeros(0, dtype=torch.int32),
        torch.tensor([[1, 1, 0, 0, 4]], dtype=torch.int32),
        zero_comm,
        4,
        torch.ones(4, dtype=torch.int32),
    )
    assert prepared.shape == (1, 5)
    local = BorderPlan.single_domain(torch.device("cpu"))
    wrong = torch.ones_like(zero_comm)
    with pytest.raises(
        RuntimeError, match="expected a zero communicator for local exchange"
    ):
        torch.ops.deepmd.prepare_border_exchange(
            local.send_nodes, local.swaps, wrong, 4, None
        )
    for swaps in (local.swaps, prepared):
        with pytest.raises(
            RuntimeError, match="expected a zero communicator for local exchange"
        ):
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
        )


@pytest.mark.native_cpu_ci
def test_border_exchange_rejects_invalid_swaps() -> None:
    """Both directions reject a self swap with unequal counts or too few rows."""
    _require_exchange("cpu")
    send = torch.tensor([0], dtype=torch.int32)
    comm = torch.zeros(1, dtype=torch.int64)
    rows = torch.arange(9, dtype=torch.float64).reshape(3, 3)
    for op in (
        torch.ops.deepmd.border_exchange,
        torch.ops.deepmd.border_exchange_backward,
    ):
        for swap in ([0, 0, 1, 2, 1], [0, 0, 1, 1, 3], [0, 0, 2, 2, 1]):
            with pytest.raises(RuntimeError, match="border_exchange"):
                op(rows, send, torch.tensor([swap], dtype=torch.int32), comm)


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.native_cpu_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_border_exchange_backward_direct(dtype: torch.dtype) -> None:
    """Repeated ghost owners receive every contribution without modifying the input."""
    ensure_border_exchange_registered()
    owners = torch.tensor([2, 0, 2], dtype=torch.int32)
    plan = self_exchange(owners, 5, 1)
    grad = torch.arange(32, dtype=dtype).reshape(8, 4)
    expected = grad.clone()
    expected[2] += grad[5] + grad[7]
    expected[0] += grad[6]
    expected[5:] = 0
    original = grad.clone()
    actual = torch.ops.deepmd.border_exchange_backward(
        grad, plan.send_nodes, plan.swaps, plan.communicator
    )
    assert actual.data_ptr() != grad.data_ptr()
    torch.testing.assert_close(grad, original, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.native_cpu_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_border_exchange_shared_branch(dtype: torch.dtype) -> None:
    """A sibling branch retains the original features and upstream gradient."""
    ensure_border_exchange_registered()
    owners = torch.tensor([0, 1], dtype=torch.int32)
    plan = self_exchange(owners, 3, 1)
    original = torch.arange(20, dtype=dtype).reshape(5, 4)
    features = original.clone().requires_grad_()
    out = plan.exchange(features)
    upstream = torch.ones_like(out)
    (grad,) = torch.autograd.grad(out + features.square(), features, upstream)
    # Only the square branch depends on the overwritten ghost inputs.
    expected = 2 * original + original.new_tensor([2, 2, 1, 0, 0])[:, None]
    torch.testing.assert_close(grad, expected, atol=0, rtol=0)
    torch.testing.assert_close(features, original)
    torch.testing.assert_close(upstream, torch.ones_like(out))


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.native_cpu_ci
def test_border_exchange_strides() -> None:
    """Both exchange directions respect strided rows across multiple swaps."""
    ensure_border_exchange_registered()
    owners = torch.tensor([0, 1], dtype=torch.int32)
    plan = self_exchange(owners, 3, 2)
    x = torch.arange(10, dtype=torch.float64).reshape(2, 5).T
    expected = x.contiguous()
    expected[:2] += x[3:]
    expected[3:] = 0
    reverse = torch.ops.deepmd.border_exchange_backward(
        x, plan.send_nodes, plan.swaps, plan.communicator
    )
    torch.testing.assert_close(reverse, expected, rtol=0, atol=0, check_stride=True)
    forward = plan.exchange(reverse)
    torch.testing.assert_close(forward[3:], expected[:2], rtol=0, atol=0)
    torch.testing.assert_close(reverse, expected, rtol=0, atol=0)


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.native_cpu_ci
def test_border_exchange_fake_layout() -> None:
    """Both directions produce fresh contiguous rows for strided inputs."""
    ensure_border_exchange_registered()
    owners = torch.tensor([0, 1], dtype=torch.int32)
    plan = self_exchange(owners, 3, 1)
    rows = torch.arange(10, dtype=torch.float64).reshape(2, 5).T
    for op in (
        torch.ops.deepmd.border_exchange,
        torch.ops.deepmd.border_exchange_backward,
    ):
        torch.library.opcheck(
            op,
            (rows, plan.send_nodes, plan.swaps, plan.communicator),
            test_utils=("test_schema", "test_faketensor"),
        )


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.native_cpu_ci
def test_border_exchange_adjoint_gradient() -> None:
    """The adjoint of reverse accumulation is the forward exchange."""
    ensure_border_exchange_registered()
    owners = torch.tensor([0, 1], dtype=torch.int32)
    plan = self_exchange(owners, 3, 1)
    x = torch.arange(10, dtype=torch.float64).reshape(5, 2).requires_grad_()
    y = torch.ops.deepmd.border_exchange_backward(
        x, plan.send_nodes, plan.swaps, plan.communicator
    )
    v = torch.arange(10, dtype=torch.float64).reshape(2, 5).T
    expected = torch.cat((v[:3], v[:2]))
    (grad,) = torch.autograd.grad(y, x, v)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)
