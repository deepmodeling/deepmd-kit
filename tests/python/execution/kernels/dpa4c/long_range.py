# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact graph inputs for charge readout and routing."""

from dataclasses import (
    replace,
)

import numpy as np
import pytest
import torch

from deepmd.execution.kernels.dpa4c.canonical import (
    long_range_op_available,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.target import (
    backend_device,
    backend_device_type,
)

from .support import (
    _cluster_graph,
)

REQUIRES_CANONICAL = pytest.mark.skipif(
    not is_nvidia(backend_device_type()) or not long_range_op_available(),
    reason="Requires the NVIDIA compact long-range operator",
)


def _canonical_inputs(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
) -> tuple:
    """Build the compact single-rank graph and keep the cell metadata on the host."""
    from deepmd.execution.neighbor.canonical_graph import (
        canonical_graph_from_neighbor_graph,
    )

    device = backend_device()
    positions = torch.as_tensor(coord, dtype=torch.float64, device="cpu")
    types = torch.as_tensor(atype, dtype=torch.int64, device="cpu")
    cells = (
        None
        if box is None
        else torch.as_tensor(
            box.reshape(len(atype), 9), dtype=torch.float64, device="cpu"
        )
    )
    graph = _cluster_graph(
        positions, types, model.get_rcut(), device=device, canonical=True, box=cells
    )
    compact = canonical_graph_from_neighbor_graph(replace(graph, n_local=graph.n_node))
    return (
        types.flatten().to(device),
        compact,
        positions.reshape(-1, 3).to(device),
        cells,
    )
