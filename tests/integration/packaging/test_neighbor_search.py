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


@pytest.mark.cuda_default_ci
def test_periodic_neighbor_search() -> None:
    # A 21 Å box exercises the external periodic cell list. Rolling the flat
    # site indices changes which atoms are adjacent across a row boundary.
    width = 21
    axis = torch.arange(width, dtype=torch.float64, device="cuda")
    sites = torch.cartesian_prod(axis, axis, axis)
    coords = torch.stack((sites, sites.roll(1, 0)))
    basis = torch.eye(3, dtype=coords.dtype, device=coords.device)
    cell = (basis * width).repeat(2, 1, 1)
    types = torch.zeros(coords.shape[:2], dtype=torch.long, device=coords.device)
    search = make_neighbor_list("auto", coords.device)
    assert isinstance(search, AdaptiveNeighborList), search

    # Each center has six unit displacements. Wrap only for the owner lookup,
    # retaining the Cartesian position of the image on the physical edge.
    directions = torch.cat((basis, -basis))
    images = coords[:, :, None, :] + directions
    strides = torch.tensor([width**2, width, 1], device=coords.device)
    owners = ((images.long() % width) * strides).sum(-1)
    nloc = len(sites)
    owners[1] = nloc + (owners[1] + 1) % nloc
    owners, order = owners.sort()
    assert not torch.equal(owners[0, 0], owners[1, 0] - nloc)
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
            edge_dtype=None,
            coord_dtype=coords.dtype,
            sort_neighbors=False,
        )
        neighbors, centers = graph.edge_index[:, graph.edge_mask]
        indices = (centers * (frames * nloc) + neighbors).argsort()
        rows = torch.arange(frames * nloc, device=coords.device)
        assert torch.equal(centers[indices], rows.repeat_interleave(6))
        assert torch.equal(neighbors[indices], owners[:frames].flatten())
        vectors = directions[order[:frames]].reshape(-1, 3)
        torch.testing.assert_close(graph.edge_vec[graph.edge_mask][indices], vectors)
        assert graph.selection is not None and graph.selection.sources is not None
        torch.testing.assert_close(
            graph.selection.sources[graph.edge_mask][indices],
            coords[:frames].reshape(-1, 3)[centers[indices]] + vectors,
        )
