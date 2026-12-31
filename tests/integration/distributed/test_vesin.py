# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vesin neighbor search on a device other than the calling thread's device."""

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.neighbor.vesin import graph as vesin_builder
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
    is_vesin_torch_available,
)

from ...python.geometry.search.graph_checks import (
    edge_multiset,
    graph_system,
)


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not is_vesin_torch_available("cuda:1"),
    reason="Requires two NVIDIA CUDA devices with Vesin",
)
def test_cross_device_search_preserves_device_and_stream() -> None:
    points, types, box = graph_system(True)
    dev1 = torch.device("cuda", 1)
    torch.empty(0, device="cuda:0")
    stream = torch.cuda.Stream(device=dev1)
    with torch.cuda.device(0), torch.cuda.stream(stream), torch.cuda.device(0):
        pts1, types1 = points[None].to(dev1), types.to(dev1)
        search = VesinNeighborSearch(skin=1.0)
        cell1 = search.upload_cells(box[None].numpy(), dev1)
        actual = vesin_builder.build_neighbor_graph_vesin(
            pts1, types1, cell1, 2.0, search=search
        )
        assert edge_multiset(actual) == edge_multiset(
            build_neighbor_graph(pts1, types1, cell1, 2.0)
        )
        cell2 = search.upload_cells((box[None] * 1.2).numpy(), dev1)
        search.compute(pts1[0], cell2[0], 2.0)
        search.clear()
        VesinNeighborSearch().compute(pts1[0], cell1[0], 2.0)
        assert (
            torch.cuda.current_device() == 0
            and torch.cuda.current_stream(dev1) == stream
        )
