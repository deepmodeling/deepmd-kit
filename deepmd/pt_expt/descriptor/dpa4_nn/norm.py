# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training dispatch for degree-balanced DPA4 normalization."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn.norm import (
    EquivariantRMSNorm as EquivariantRMSNormDP,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.kernels.utils import (
    triton_train_level,
)
from deepmd.pt_expt.runtime.precision import (
    supports_block_kernels,
)


@torch_module
class EquivariantRMSNorm(EquivariantRMSNormDP):
    """Keep one angular state and its reduction in the same training tile."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._triton_train = False
        # One program reduces one packed node. The largest tile spans
        # 64 values per lane across eight warps.
        width = (self.lmax + 1) ** 2 * self.channels
        if triton_train_level() and self.n_focus == 1 and width <= 16384:
            from deepmd.pt_expt.kernels.triton.sezm import (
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
        from deepmd.pt_expt.kernels.triton.sezm.equivariant_rms import (
            equivariant_rms,
        )

        # A slice of active degrees can have a non-dense node stride.
        state = x.float()
        if state.stride(-1) != 1 or state.stride(1) != self.channels:
            state = state.contiguous()
        y = equivariant_rms(state, self.balance_weight.contiguous(), self.eps)
        scale = self.adam_scale.index_select(0, self.expand_index)
        return (y * scale + self.scalar_mask * self.bias).to(x.dtype)
