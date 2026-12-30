# SPDX-License-Identifier: LGPL-3.0-or-later
"""RepFlow feature gathering and halo exchange for PyTorch export."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.descriptor.repflows import (
    DescrptBlockRepflows as DescrptBlockRepflowsDP,
)
from deepmd.dpmodel.descriptor.repflows import RepFlowLayer as RepFlowLayerDP
from deepmd.pt_expt.common import (
    register_dpmodel_mapping,
    torch_module,
)
from deepmd.pt_expt.execution.communication import (
    exchange_graph_rows,
)

if TYPE_CHECKING:
    import torch


@torch_module
class RepFlowLayer(RepFlowLayerDP):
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


@torch_module
class DescrptBlockRepflows(DescrptBlockRepflowsDP):
    """Exchange RepFlow node features between owners and their halo sites."""

    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)


# Explicit converters take precedence over a generic wrapper cached before
# the descriptor registry is imported.
register_dpmodel_mapping(
    RepFlowLayerDP,
    lambda v: RepFlowLayer.deserialize(v.serialize()),
)
register_dpmodel_mapping(
    DescrptBlockRepflowsDP,
    lambda v: DescrptBlockRepflows.deserialize(v.serialize()),
)
