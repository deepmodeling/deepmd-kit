# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA3 RepFlow feature gathering and halo exchange."""

import torch

from deepmd.dpmodel.descriptor import (
    repflows,
)
from deepmd.dpmodel.descriptor.dpa3 import DescrptDPA3 as DescrptDPA3DP
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
    EnvironmentDescriptor,
)
from deepmd.execution.geometry.communication import (
    exchange_graph_rows,
)
from deepmd.execution.layers.network import (
    TypeEmbedNet,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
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
    _pair_exclude_mask_cls = PairExcludeMask
    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)


class DescrptDPA3(EnvironmentDescriptor, DescrptDPA3DP):
    _repflows_cls = DescrptBlockRepflows
    _type_embedding_cls = TypeEmbedNet

    @torch.autocast("cuda", enabled=False)
    def _charge_spin_embedding(self, charge_spin: torch.Tensor) -> torch.Tensor:
        """Keep electronic conditioning in the descriptor precision."""
        return super()._charge_spin_embedding(charge_spin)

    def _environment_blocks(self) -> tuple[DescriptorModule, ...]:
        return (self.repflows,)
