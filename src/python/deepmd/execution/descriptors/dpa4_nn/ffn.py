# SPDX-License-Identifier: LGPL-3.0-or-later
"""Equivariant feed-forward layers for interaction blocks and readout."""

from deepmd.dpmodel.descriptor.dpa4_nn.ffn import EquivariantFFN as EquivariantFFNDP
from deepmd.execution.bindings.module import (
    Module,
)

from .activation import (
    GatedActivation,
)
from .grid_net import (
    S2GridNet,
    SO3GridNet,
)
from .so3 import (
    SO3Linear,
)


class EquivariantFFN(Module, EquivariantFFNDP):
    """Bind spherical channel mixing and the configured nonlinearity."""

    _linear_cls = SO3Linear
    _so3_grid_cls = SO3GridNet
    _s2_grid_cls = S2GridNet
    _gated_activation_cls = GatedActivation

    def _clear_inference_weights(self) -> None:
        """Discard projections composed from the input and branch weights."""
        super()._clear_inference_weights()
        if self._folded_weight is not None:
            self._clear_folded_weights()
