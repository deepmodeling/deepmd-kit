# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable interaction kernels on the pair graph."""

import torch

from deepmd.dpmodel.long_range import (
    kernel,
)
from deepmd.model.module import (
    Module,
)


class BaseInteractionKernel(
    Module, kernel.BaseInteractionKernel, registry=kernel.BaseInteractionKernel
):
    """Interaction kernel with a pair-parallel reduction for symbolic batches."""

    @classmethod
    def _implementation(cls, definition: type) -> type["BaseInteractionKernel"] | None:
        return _KERNELS.get(definition)

    def pair_coefficients(
        self, r_sq: torch.Tensor, src: torch.Tensor, n: int
    ) -> dict[str, torch.Tensor]:
        coefficients = self.coefficients(r_sq)
        # A graph traced for a symbolic pair count plans the reduction of the
        # coefficient gradients over the pairs before it sees a batch. In
        # training the coefficients therefore reach the pairs through the node
        # axis, which turns that reduction into a scatter over the pairs and a
        # sum over the nodes, parallel in the pair count of every batch. A
        # concrete pair count is reduced directly.
        if not (self.training and isinstance(r_sq.shape[0], torch.SymInt)):
            return coefficients
        return {
            name: value.expand(n, *value.shape)[src]
            for name, value in coefficients.items()
        }


class LESKernel(BaseInteractionKernel, kernel.LESKernel):
    """Gaussian charge interaction with a positive inverse width."""


class SOGKernel(BaseInteractionKernel, kernel.SOGKernel):
    """Sum of Gaussians with independent amplitudes and positive widths."""


_KERNELS = {kernel.LESKernel: LESKernel, kernel.SOGKernel: SOGKernel}
