# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 radial basis, cutoff envelope and learned radial embedding."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.descriptor.dpa4_nn import (
    radial,
)
from deepmd.dpmodel.neighbor import (
    cutoff,
)
from deepmd.execution.layers.module import (
    Module,
)

from .norm import (
    RMSNorm,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


class RadialMLP(Module, radial.RadialMLP):
    """Radial embedding with a registered sequence of linear and nonlinear layers."""

    _norm_cls = RMSNorm


class C3CutoffEnvelope(Module, cutoff.C3CutoffEnvelope):
    """Polynomial cutoff envelope for edge distances."""


class RadialBasis(Module, radial.RadialBasis):
    """Radial basis with fixed or learned frequencies."""

    _envelope_cls = C3CutoffEnvelope

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_freqs, "adam"
