# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repformer halo exchange for PyTorch export."""

from deepmd.dpmodel.descriptor.repformers import (
    DescrptBlockRepformers as DescrptBlockRepformersDP,
)
from deepmd.pt_expt.common import (
    register_dpmodel_mapping,
    torch_module,
)
from deepmd.pt_expt.execution.communication import (
    exchange_graph_rows,
)


@torch_module
class DescrptBlockRepformers(DescrptBlockRepformersDP):
    """pt_expt wrapper for the Repformers descriptor block."""

    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)


register_dpmodel_mapping(
    DescrptBlockRepformersDP,
    lambda v: DescrptBlockRepformers.deserialize(v.serialize()),
)
