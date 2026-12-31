# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
)
from typing import (
    ClassVar,
)

import torch

from deepmd.dpmodel.fitting.dpa4_ener import (
    CaseFiLMConditioner as CaseFiLMConditionerDP,
)
from deepmd.dpmodel.fitting.dpa4_ener import GLUFittingNet as GLUFittingNetDP
from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMEnergyFittingNet as SeZMEnergyFittingNetDP,
)
from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMNetworkCollection as SeZMNetworkCollectionDP,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.layers.network import (
    NativeLayer,
)

from .invar_fitting import (
    InvariantFittingModule,
)


class CaseFiLMConditioner(Module, CaseFiLMConditionerDP):
    """Conditioner with independent scale and shift strengths."""

    def expanded_input_weights(
        self, source: "CaseFiLMConditioner", block: slice
    ) -> dict[torch.Tensor, torch.Tensor]:
        """Preserve case modulation when the descriptor gains a block of features."""
        # The latent code has no physical ordering. Keep its existing prefix
        # and let the additional units learn through initially zero projections.
        code = self.case_layer2.w.detach().clone()
        code[:, : source.code_dim] = source.case_layer2.w
        weights = {self.case_layer2.w: code}
        for index, (old, new) in enumerate(
            zip(source.projectors, self.projectors, strict=True)
        ):
            value = torch.zeros_like(new)
            active = value[: source.code_dim]
            if index == 0:
                # The input gain and shift each follow the descriptor layout.
                # Hidden layers retain both their sizes and feature order.
                before = old.view(source.code_dim, 2, -1)
                after = active.view(source.code_dim, 2, -1)
                after[..., : block.start] = before[..., : block.start]
                after[..., block.stop :] = before[..., block.start :]
            else:
                active.copy_(old)
            weights[new] = value
        return weights

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_case_film_scale_strength_log, "adam"
        yield self.adam_case_film_shift_strength_log, "adam"


class GLUFittingNet(Module, GLUFittingNetDP):
    """Gated readout with optional case modulation."""

    _case_film_cls = CaseFiLMConditioner


class SeZMNetworkCollection(Module, SeZMNetworkCollectionDP):
    """Bind one network per type or one shared network for all types."""

    NETWORK_TYPE_MAP: ClassVar[dict[str, type]] = {
        "sezm_fitting_network": GLUFittingNet,
    }

    def _bind_networks(self, networks: torch.nn.ModuleList) -> None:
        # Checkpoints store three names for the same sequence of layers.
        self._module_networks = self.networks = self._networks = networks


class SeZMEnergyFittingNet(InvariantFittingModule, SeZMEnergyFittingNetDP):
    """Energy readout with gated hidden layers."""

    _network_collection = SeZMNetworkCollection

    def input_projection(self, index: int) -> NativeLayer:
        """Return the first gated projection or the direct linear readout."""
        net = self.nets[index]
        return net.hidden_layers[0] if net.hidden_layers else net.output_layer
