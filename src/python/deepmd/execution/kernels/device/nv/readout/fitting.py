# SPDX-License-Identifier: LGPL-3.0-or-later
"""NVIDIA fitting layouts, launch eligibility and backward weight packing."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from deepmd.dpmodel.fitting.heads.dpa4_energy import (
        GLUFittingNet,
    )

SWIGLU = 2


def hidden_width(weight: torch.Tensor, activation: int) -> int:
    """Return the hidden width after combining the SwiGLU value and gate."""
    columns = int(weight.shape[1])
    return columns // 2 if activation == SWIGLU else columns


def swiglu_rejection(net: GLUFittingNet) -> str | None:
    """Return the first constraint preventing the fused NVIDIA SwiGLU projection."""
    hidden = net.hidden_layers
    if net.activation_function != "silu" or len(hidden) != 2:
        return "gated fitting requires two SwiGLU hidden layers"
    width = hidden[1].w.shape[0]
    if width <= 0 or width % 32 or width > 1024:
        return "SwiGLU widths must be positive multiples of 32 up to 1024"
    if net.output_layer.w.shape[0] != width or any(
        layer.w.shape[1] != 2 * width or layer.resnet for layer in hidden
    ):
        return "SwiGLU layers must share one width and omit residuals"
    if any(
        layer.activation_function.lower() not in ("none", "linear") for layer in hidden
    ):
        return "SwiGLU value and gate projections must be linear"
    return None


def has_fused_route(
    device: torch.device, weights: list[torch.Tensor], activation: int, largest: int
) -> bool:
    """Check the full tile and the tail, which can select different kernels."""
    choices = getattr(torch.ops.deepmd, "graph_fitting_route_choices", None)
    return choices is not None and any(
        choices(device.index, weights, nodes, activation) for nodes in (1, largest)
    )


@torch.no_grad()
def pack_transposes(
    weights: list[torch.Tensor], activation: int, largest: int
) -> torch.Tensor | None:
    """Pack immutable float4-aligned rows only for a fused backward pass."""
    if not has_fused_route(weights[0].device, weights, activation, largest):
        return None
    return torch.cat(
        [torch.nn.functional.pad(w.mT, (0, -w.shape[0] % 4)).flatten() for w in weights]
    )
