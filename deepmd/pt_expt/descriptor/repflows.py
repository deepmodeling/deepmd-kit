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
    exchange_extended_rows,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.descriptor.descriptor import (
        FeatureMapping,
    )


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
    """pt_expt wrapper for the RepFlow descriptor block."""

    def _exchange_ghosts(
        self,
        node_ebd: torch.Tensor,
        feature_mapping: FeatureMapping | None,
        comm_dict: dict | None,
        nall: int,
        nloc: int,
    ) -> torch.Tensor:
        if comm_dict is None:
            return super()._exchange_ghosts(
                node_ebd,
                feature_mapping,
                comm_dict,
                nall,
                nloc,
            )
        if self.use_loc_mapping:
            raise RuntimeError(
                "DescrptBlockRepflows._exchange_ghosts: comm_dict is "
                "set but use_loc_mapping=True. Multi-rank parallel "
                "inference requires use_loc_mapping=False so per-layer "
                "ghost exchange is meaningful."
            )
        return exchange_extended_rows(node_ebd, comm_dict, nall, nloc)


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
