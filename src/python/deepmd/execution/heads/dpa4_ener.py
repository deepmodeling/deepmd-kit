# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMEnergyFittingNet as SeZMEnergyFittingNetDP,
)
from deepmd.dpmodel.nn.network import (
    NativeLayer,
)

from .invar_fitting import (
    InvariantFittingModule,
)


class SeZMEnergyFittingNet(InvariantFittingModule, SeZMEnergyFittingNetDP):
    """Energy readout with gated hidden layers."""

    def input_projection(self, index: int) -> NativeLayer:
        """Return the first gated projection or the direct linear readout."""
        net = self.nets[index]
        return net.hidden_layers[0] if net.hidden_layers else net.output_layer
