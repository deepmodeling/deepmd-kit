# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 activations with the optional fused gated-activation kernel.

For :class:`GatedActivation`, one fused Triton kernel per focus stream
replaces the gate projection, the sigmoid expansion and the degree-wise
multiply of the self-gated focus-major layout. The gate is resolved at
construction so export records a static dispatch choice; unsupported layouts
retain the dpmodel reference path.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.descriptor.dpa4_nn import (
    activation,
)
from deepmd.execution.kernels.dispatch import (
    triton_infer_level,
    triton_train_level,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    active_triton_level,
)

from .so3 import (
    FocusLinear,
)

if TYPE_CHECKING:
    import torch


class GatedActivation(Module, activation.GatedActivation):
    """Gated SO(2) activation with an opt-in fused Triton kernel."""

    _focus_linear_cls = FocusLinear

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Wider layouts exceed the measured register budget for a focus
        # stream. Leave those expressions available to compiler fusion.
        self._export_cuda: bool | None = None
        self.triton_infer_level = triton_infer_level()
        self.triton_train_level = triton_train_level()
        self._fused_gated_act = None
        register_footprint_ok = self.channels <= 32 or (
            self.channels <= 64 and self.lmax <= 3
        )
        if (
            1 <= self.lmax <= 6
            and self.mmax == 1
            and self.layout == "fndc"
            and self.activation_function == "silu"
            and not self.mlp_bias
            and self.experts is None
            and register_footprint_ok
            and max(self.triton_infer_level, self.triton_train_level) >= 1
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.gated_activation import (
                fused_gated_activation,
            )

            self._fused_gated_act = fused_gated_activation

    def set_export_device(self, device: torch.device) -> None:
        """Select the deployment device when tracing with CPU tensors."""
        self._export_cuda = is_nvidia(device)

    def call(
        self,
        x: torch.Tensor,
        gate: torch.Tensor | None = None,
        route: Any = None,
    ) -> torch.Tensor:
        target_cuda = x.is_cuda if self._export_cuda is None else self._export_cuda
        if (
            self._fused_gated_act is not None
            and gate is None
            and target_cuda
            and active_triton_level(self) >= 1
        ):
            n_focus, n_edge = x.shape[0], x.shape[1]
            weight = self.gate_linear.weight.view(
                self.channels, self.n_focus, self.lmax * self.channels
            )
            out = self._fused_gated_act(
                x.reshape(n_focus, n_edge, x.shape[2] * x.shape[3]).contiguous(),
                weight.permute(1, 0, 2).contiguous(),
                weight.permute(1, 2, 0).contiguous(),
                self.lmax,
                self.channels,
            )
            return out.view_as(x)
        return super().call(x, gate, route)
