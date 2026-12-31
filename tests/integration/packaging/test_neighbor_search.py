# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise both periodic neighbor searches in an installed NVIDIA wheel."""

import pytest
import torch

from deepmd.execution.neighbor.nvalchemi.bounded import (
    NvNeighborList,
)
from deepmd.execution.neighbor.ranked import (
    AdaptiveNeighborList,
    build_ranked_graph,
    make_neighbor_list,
)
from deepmd.execution.neighbor.vesin.bounded import (
    VesinNeighborList,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)


@pytest.mark.skipif(not is_nvidia(DEVICE), reason="Requires NVIDIA CUDA")
def test_periodic_neighbor_search() -> None:
    # The batch is wide enough to exercise the external periodic cell list
    # even on builds with native compact graph support for smaller systems.
    width = 21
    axis = torch.arange(width, dtype=torch.float64, device=DEVICE)
    coords = torch.cartesian_prod(axis, axis, axis).repeat(2, 1, 1)
    basis = torch.eye(3, dtype=coords.dtype, device=DEVICE)
    cell = (basis * width).repeat(2, 1, 1)
    types = torch.zeros(coords.shape[:2], dtype=torch.long, device=DEVICE)
    search = make_neighbor_list("auto", coords.device)
    assert isinstance(search, AdaptiveNeighborList), search
    # The origin has six unit displacements. Its three negative neighbors
    # are owned by sites on the opposite faces of the periodic box.
    directions = torch.cat((basis, -basis))
    strides = torch.tensor([width**2, width, 1], device=DEVICE)
    owners, order = torch.cat((strides, (width - 1) * strides)).sort()
    nloc = coords.shape[1]
    for frames, expected in ((1, VesinNeighborList), (2, NvNeighborList)):
        active = search.resolve(coords[:frames], types[:frames])
        assert isinstance(active, expected), (frames, active)
        graph = build_ranked_graph(
            coords[:frames],
            types[:frames],
            cell[:frames],
            1.25,
            [8],
            neighbor_list=active,
            pair_excl=None,
            edge_dtype=coords.dtype,
            coord_dtype=coords.dtype,
            sort_neighbors=False,
        )
        # Each site of the simple cubic lattice has six images in this shell.
        assert graph.edge_vec.device == coords.device
        neighbors, centers = graph.edge_index[:, graph.edge_mask]
        counts = torch.bincount(centers, minlength=frames * nloc)
        assert torch.all(counts == 6)
        assert torch.equal(neighbors // nloc, centers // nloc)

        vectors = graph.edge_vec[graph.edge_mask]
        for frame in range(frames):
            corner = centers == frame * nloc
            ids, indices = neighbors[corner].sort()
            assert torch.equal(ids, owners + frame * nloc)
            torch.testing.assert_close(vectors[corner][indices], directions[order])
