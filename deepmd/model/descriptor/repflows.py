# SPDX-License-Identifier: LGPL-3.0-or-later
"""RepFlow feature gathering and halo exchange for PyTorch export."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.descriptor import (
    repflows,
)
from deepmd.execution.communication import (
    exchange_graph_rows,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)
from deepmd.model.module import (
    Module,
)

if TYPE_CHECKING:
    import torch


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
