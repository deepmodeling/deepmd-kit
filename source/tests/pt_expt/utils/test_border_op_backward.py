# SPDX-License-Identifier: LGPL-3.0-or-later
"""Self-exchange and adjoint checks for exported border operators."""

import pytest
import torch

from deepmd.pt_expt.execution.communication import (
    ensure_comm_registered,
)


def _build_self_swap(nloc: int, owners: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Build a one-rank plan. The caller owns the int32 send list during exchange."""
    ensure_comm_registered()
    nghost = owners.numel()
    return (
        torch.tensor([owners.data_ptr()], dtype=torch.int64),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.tensor([nghost], dtype=torch.int32),
        torch.tensor([nghost], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        torch.tensor(nloc, dtype=torch.int32),
        torch.tensor(nghost, dtype=torch.int32),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_border_op_backward_direct(dtype: torch.dtype) -> None:
    """Repeated ghost owners receive every contribution without modifying the input."""
    owners = torch.tensor([2, 0, 2], dtype=torch.int32)
    comm = _build_self_swap(5, owners)
    grad = torch.arange(32, dtype=dtype).reshape(8, 4)
    expected = grad.clone()
    expected[2] += grad[5] + grad[7]
    expected[0] += grad[6]
    expected[5:] = 0
    original = grad.clone()
    actual = torch.ops.deepmd_export.border_op_backward(*comm[:5], grad, *comm[5:])
    assert actual.data_ptr() != grad.data_ptr()
    torch.testing.assert_close(grad, original, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_border_op_export_autograd(dtype: torch.dtype) -> None:
    """A sibling branch retains the original features and upstream gradient."""
    owners = torch.tensor([0, 1], dtype=torch.int32)
    comm = _build_self_swap(3, owners)
    original = torch.arange(20, dtype=dtype).reshape(5, 4)
    features = original.clone().requires_grad_()
    out = torch.ops.deepmd_export.border_op(*comm[:5], features, *comm[5:])
    upstream = torch.ones_like(out)
    (grad,) = torch.autograd.grad(out + features.square(), features, upstream)
    # Only the square branch depends on the overwritten ghost inputs.
    expected = 2 * original + original.new_tensor([2, 2, 1, 0, 0])[:, None]
    torch.testing.assert_close(grad, expected, atol=0, rtol=0)
    torch.testing.assert_close(features, original)
    torch.testing.assert_close(upstream, torch.ones_like(out))


def test_export_backward_op_semantics_self_comm() -> None:
    """Reverse accumulation followed by forward exchange refreshes ghost rows."""
    owners = torch.tensor([0, 1], dtype=torch.int32)
    comm = _build_self_swap(3, owners)
    x = torch.arange(10, dtype=torch.float64).reshape(2, 5).T
    expected = x.contiguous()
    expected[:2] += x[3:]
    expected[3:] = 0
    reverse = torch.ops.deepmd_export.border_op_backward(*comm[:5], x, *comm[5:])
    torch.testing.assert_close(reverse, expected, rtol=0, atol=0, check_stride=True)
    forward = torch.ops.deepmd_export.border_op(*comm[:5], reverse, *comm[5:])
    torch.testing.assert_close(forward[3:], expected[:2], rtol=0, atol=0)
    torch.testing.assert_close(reverse, expected, rtol=0, atol=0)


def test_export_border_op_layout() -> None:
    """Both directions produce fresh contiguous rows for strided inputs."""
    owners = torch.tensor([0, 1], dtype=torch.int32)
    comm = _build_self_swap(3, owners)
    rows = torch.arange(10, dtype=torch.float64).reshape(2, 5).T
    for op in (
        torch.ops.deepmd_export.border_op,
        torch.ops.deepmd_export.border_op_backward,
    ):
        torch.library.opcheck(
            op,
            (*comm[:5], rows, *comm[5:]),
            test_utils=("test_schema", "test_faketensor"),
        )


def test_export_backward_op_gradient_is_border_op() -> None:
    """The adjoint of reverse accumulation is the forward exchange."""
    owners = torch.tensor([0, 1], dtype=torch.int32)
    comm = _build_self_swap(3, owners)
    x = torch.arange(10, dtype=torch.float64).reshape(5, 2).requires_grad_()
    y = torch.ops.deepmd_export.border_op_backward(*comm[:5], x, *comm[5:])
    v = torch.arange(10, dtype=torch.float64).reshape(2, 5).T
    expected = torch.cat((v[:3], v[:2]))
    (grad,) = torch.autograd.grad(y, x, v)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)
