# SPDX-License-Identifier: LGPL-3.0-or-later
"""First and mixed derivatives of tabulated interpolation and contraction."""

import torch


def check_derivatives(
    actual: torch.Tensor,
    expected: torch.Tensor,
    inputs: tuple[torch.Tensor, ...],
    cotangent: torch.Tensor,
    directions: tuple[torch.Tensor, ...],
) -> None:
    """Compare each input gradient and its directional derivative in the cotangent."""
    cotangent.requires_grad_()

    def responses(y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        first = torch.autograd.grad(y, inputs, cotangent, create_graph=True)
        (second,) = torch.autograd.grad(first, cotangent, directions)
        return y, *first, second

    tol = 1e-10 if actual.dtype == torch.float64 else 1e-5
    torch.testing.assert_close(
        responses(actual), responses(expected), rtol=tol, atol=tol
    )
