# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet as EnergyFittingNetDP
from deepmd.pt_expt.common import (
    promote_buffers,
    torch_module,
)
from deepmd.pt_expt.kernels.graph_fitting import (
    fitting_eligible,
    graph_fitting,
)
from deepmd.pt_expt.kernels.graph_fitting import op_available as fused_fitting_available
from deepmd.pt_expt.kernels.utils import (
    fused_operators_enabled,
)

from .base_fitting import (
    BaseFitting,
)
from .invar_fitting import (
    ExpertFittingParameters,
    SharesInvarParams,
)


@BaseFitting.register("ener")
@torch_module
class EnergyFittingNet(SharesInvarParams, ExpertFittingParameters, EnergyFittingNetDP):
    def _set_layer_experts(self, updates: list) -> None:
        super()._set_layer_experts(updates)
        for update in self.layer_experts:
            if update is not None and not update.merged:
                promote_buffers(
                    update.router, ("adam_type_embedding",), update.trainable
                )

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
        return_middle_output: bool = False,
        condition: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Graph-native fitting forward, fused when the backend supports it.

        An inference-mode call on an eligible network (see
        :func:`~deepmd.pt_expt.kernels.graph_fitting.fitting_eligible`)
        routes through the fused operator of the backend device; anything else
        keeps the dpmodel reference. Routing resolves against the backend
        device rather than a traced tensor, because every export traces on CPU
        and moves the program afterwards. A vacuum reference per type is a
        constant that enters the operator through the bias; references that
        follow the atoms (an MoE descriptor) keep the reference path, as does
        an MoE network. The fused operator returns the output alone, so a call
        that also asks for the middle output keeps the reference.
        """
        if (
            not self.training
            and not self.has_experts()
            and not return_middle_output
            and fparam is None
            and aparam is None
            and (vacuum_descriptor is None or vacuum_descriptor.ndim == 2)
            and fused_operators_enabled()
            and fused_fitting_available()
            and fitting_eligible(self)
        ):
            atom_bias = self.bias_atom_e
            if self.vacuum_ref:
                atom_bias = atom_bias - self.vacuum_property(vacuum_descriptor).to(
                    atom_bias.dtype
                )
            return graph_fitting(self, descriptor, atype, atom_bias)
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
            return_middle_output=return_middle_output,
            condition=condition,
        )
