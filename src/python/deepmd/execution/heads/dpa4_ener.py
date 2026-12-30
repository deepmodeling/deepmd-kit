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

from .invar_fitting import (
    InvariantFittingModule,
)


class CaseFiLMConditioner(Module, CaseFiLMConditionerDP):
    """Conditioner with independent scale and shift strengths."""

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
