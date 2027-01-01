# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA3 RepFlow feature gathering and halo exchange."""

import torch

from deepmd.dpmodel.descriptor import (
    repflows,
)
from deepmd.dpmodel.descriptor.dpa3 import DescrptDPA3 as DescrptDPA3DP
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
    EnvironmentDescriptor,
    has_trainable_parameters,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.layers.network import (
    TypeEmbedNet,
)
from deepmd.execution.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.execution.runtime.communication import (
    exchange_graph_rows,
)


class RepFlowLayer(Module, repflows.RepFlowLayer):
    """Gather node and edge features for indexed RepFlow messages."""

    @staticmethod
    def _gather_features(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather rows from a two-dimensional feature matrix."""
        # On large CUDA gathers of short aligned rows, indexing the transposed
        # view parallelizes over indices as well as channels. The reverse
        # scatter has a higher fixed cost for small inputs and wide rows.
        if (
            values.is_cuda
            and isinstance(indices.shape[0], int)
            and indices.shape[0] >= 262144
            and values.shape[1] <= 32
            and values.shape[1] * values.element_size() % 16 == 0
            and values.is_contiguous()
        ):
            return values.mT.index_select(1, indices).mT
        return values.index_select(0, indices)


class DescrptBlockRepflows(DescriptorModule, repflows.DescrptBlockRepflows):
    """Exchange RepFlow node features between owners and their halo sites."""

    _layer_cls = RepFlowLayer
    _pair_exclusions_cls = PairExclusions
    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)


class DescrptDPA3(EnvironmentDescriptor, DescrptDPA3DP):
    _repflows_cls = DescrptBlockRepflows
    _type_embedding_cls = TypeEmbedNet

    def may_have_unused_parameters(self, fitting: BaseFitting) -> bool:
        """Follow the node, edge and angle dependencies in reverse layer order."""
        edges, angles = fitting.requires_rotation, False
        for layer in reversed(self.repflows.layers):
            # Sequential updates feed angles into edges and edges into nodes
            # within a layer. Parallel updates pass each message to the next.
            if layer.sequential_update:
                edges = angles = True
            if not edges and has_trainable_parameters(
                layer.edge_self_linear,
                layer.edge_angle_linear1,
                layer.edge_angle_linear2,
                layer.a_compress_n_linear,
                layer.a_compress_e_linear,
                layer.e_residual,
            ):
                return True
            if not angles and has_trainable_parameters(
                layer.angle_self_linear, layer.a_residual
            ):
                return True
            # Both factored and concatenated messages omit empty channel ranges.
            if has_trainable_parameters(
                layer.a_compress_n_linear if not layer.n_a_compress_dim else None,
                layer.a_compress_e_linear if not layer.e_a_compress_dim else None,
            ):
                return True
            angles = edges and layer.update_angle
            edges = True
        return (not edges and has_trainable_parameters(self.repflows.edge_embd)) or (
            not angles and has_trainable_parameters(self.repflows.angle_embd)
        )

    @torch.autocast("cuda", enabled=False)
    def _charge_spin_embedding(self, charge_spin: torch.Tensor) -> torch.Tensor:
        """Keep electronic conditioning in the descriptor precision."""
        return super()._charge_spin_embedding(charge_spin)
