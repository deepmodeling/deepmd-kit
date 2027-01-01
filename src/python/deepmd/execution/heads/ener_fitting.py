# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet as EnergyFittingNetDP
from deepmd.execution.kernels.dispatch import (
    fused_operators_enabled,
)
from deepmd.execution.kernels.fitting.graph import (
    FittingLayout,
    fitting_layout,
    graph_fitting,
)
from deepmd.execution.kernels.fitting.graph import (
    op_available as fused_fitting_available,
)

from .invar_fitting import (
    InvariantFittingModule,
)


class EnergyFittingNet(InvariantFittingModule, EnergyFittingNetDP):
    def call_graph(
        self,
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        gr: torch.Tensor | None = None,
        g2: torch.Tensor | None = None,
        h2: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        vacuum_descriptor: torch.Tensor | None = None,
        feature_outputs: dict[str, torch.Tensor] | None = None,
        condition: Any = None,
        node_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate an eligible inference network with the fused fitting operator.

        Resolve the layout for the deployment device. The operator accepts
        a bias per type, including an isolated reference shared by that type.
        Node-specific references and requests for intermediate activations
        require the ordinary network.
        """
        if (
            not self.training
            and feature_outputs is None
            and fparam is None
            and aparam is None
            and (vacuum_descriptor is None or vacuum_descriptor.ndim == 2)
            and fused_operators_enabled()
            and fused_fitting_available()
            and isinstance(layout := fitting_layout(self), FittingLayout)
        ):
            atom_bias = self.bias_atom_e
            if self.vacuum_ref:
                atom_bias = atom_bias - self.vacuum_property(vacuum_descriptor).to(
                    atom_bias.dtype
                )
            return graph_fitting(self, descriptor, atype, atom_bias, layout=layout)
        return EnergyFittingNetDP.call_graph(
            self,
            descriptor,
            atype,
            gr=gr,
            g2=g2,
            h2=h2,
            fparam=fparam,
            aparam=aparam,
            vacuum_descriptor=vacuum_descriptor,
            feature_outputs=feature_outputs,
            condition=condition,
            node_mask=node_mask,
        )
