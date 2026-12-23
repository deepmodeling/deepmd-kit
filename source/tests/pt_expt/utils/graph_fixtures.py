# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from typing import (
    Any,
)

import torch


def padded_storage(graph: Any, slots: int) -> Any:
    """Return ``graph`` with ``slots`` guard slots past its edge storage.

    The guard slots hold zero bond vectors and the identity entries of the
    source order, and belong to no row of either CSR, as the guard slots of a
    storage that a candidate count sizes do.
    """
    storage = graph.source.shape[0]
    order = torch.arange(
        storage, storage + slots, dtype=torch.int64, device=graph.source.device
    )
    source = torch.cat([graph.source, graph.source.new_zeros(slots)])
    return dataclasses.replace(
        graph,
        source=source,
        _origin=source,
        edge_vec=torch.cat([graph.edge_vec, graph.edge_vec.new_zeros(slots, 3)]),
        source_order=torch.cat(
            [graph.source_order, order.to(graph.source_order.dtype)]
        ),
    )
