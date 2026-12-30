# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 radial basis, cutoff envelope and learned radial embedding."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn import (
    radial,
)
from deepmd.dpmodel.neighbor import (
    cutoff,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.layers.network import (
    _torch_activation,
)

from .norm import (
    RMSNorm,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


class _ScalarActivation(torch.nn.Module):
    """Traceable scalar activation at a fixed position in the radial network."""

    def __init__(self, activation_function: str) -> None:
        super().__init__()
        self.activation_function = activation_function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _torch_activation(x, self.activation_function)


class RadialMLP(Module, radial.RadialMLP):
    """Radial embedding with a registered sequence of linear and nonlinear layers."""

    _norm_cls = RMSNorm
    _activation = _ScalarActivation


class C3CutoffEnvelope(Module, cutoff.C3CutoffEnvelope):
    """Polynomial cutoff envelope for edge distances."""


class RadialBasis(Module, radial.RadialBasis):
    """Radial basis with fixed or learned frequencies."""

    _envelope_cls = C3CutoffEnvelope

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_freqs, "adam"
