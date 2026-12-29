# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repformer halo exchange for PyTorch export."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.descriptor.repformers import (
    DescrptBlockRepformers as DescrptBlockRepformersDP,
)
from deepmd.pt_expt.common import (
    register_dpmodel_mapping,
    torch_module,
)
from deepmd.pt_expt.execution.communication import (
    exchange_extended_rows,
    exchange_graph_rows,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.descriptor.descriptor import (
        FeatureMapping,
    )


@torch_module
class DescrptBlockRepformers(DescrptBlockRepformersDP):
    """pt_expt wrapper for the Repformers descriptor block."""

    def _exchange_ghosts(
        self,
        g1: torch.Tensor,
        feature_mapping: FeatureMapping | None,
        comm_dict: dict | None,
        nall: int,
        nloc: int,
    ) -> torch.Tensor:
        if comm_dict is None:
            return super()._exchange_ghosts(
                g1,
                feature_mapping,
                comm_dict,
                nall,
                nloc,
            )
        return exchange_extended_rows(g1, comm_dict, nall, nloc)

    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)


register_dpmodel_mapping(
    DescrptBlockRepformersDP,
    lambda v: DescrptBlockRepformers.deserialize(v.serialize()),
)
