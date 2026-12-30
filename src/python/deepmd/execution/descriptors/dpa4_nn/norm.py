# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training dispatch for degree-balanced DPA4 normalization."""

from collections.abc import (
    Iterator,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn import (
    norm,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.kernels.dispatch import (
    triton_train_level,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)


class _RMSNorm(Module):
    """Affine scales are optimized without weight decay at every degree."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_scale, "adam"


class RMSNorm(_RMSNorm, norm.RMSNorm):
    """Channel-wise RMS normalization."""


class ScalarRMSNorm(_RMSNorm, norm.ScalarRMSNorm):
    """Per-focus scalar RMS normalization."""


class ReducedEquivariantRMSNorm(_RMSNorm, norm.ReducedEquivariantRMSNorm):
    """Degree-balanced RMS normalization on truncated orders."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield from super().parameter_roles()
        yield self.bias0, "adam"


class EquivariantRMSNorm(_RMSNorm, norm.EquivariantRMSNorm):
    """Keep one angular state and its reduction in the same training tile."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield from super().parameter_roles()
        yield self.bias, "adam"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._triton_train = False
        # One program reduces one packed node. The largest tile spans
        # 64 values per lane across eight warps.
        width = (self.lmax + 1) ** 2 * self.channels
        if triton_train_level() and self.n_focus == 1 and width <= 16384:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
                TRITON_AVAILABLE,
            )

            self._triton_train = TRITON_AVAILABLE

    def call(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            or not self._triton_train
            or not supports_block_kernels(self.training)
            or not isinstance(x, torch.Tensor)
            or not x.is_cuda
            or x.shape[1:] != (self.balance_weight.numel(), 1, self.channels)
            or self.balance_weight.dtype != torch.float32
            or x.dtype not in (torch.float32, torch.bfloat16)
        ):
            return super().call(x)
        from deepmd.execution.kernels.dpa4.gpu.nv.triton.equivariant_rms import (
            equivariant_rms,
        )

        # A slice of active degrees can have a non-dense node stride.
        state = x.float()
        if state.stride(-1) != 1 or state.stride(1) != self.channels:
            state = state.contiguous()
        y = equivariant_rms(state, self.balance_weight.contiguous(), self.eps)
        scale = self.adam_scale.index_select(0, self.expand_index)
        return (y * scale + self.scalar_mask * self.bias).to(x.dtype)
