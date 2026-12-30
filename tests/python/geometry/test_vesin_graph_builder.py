# SPDX-License-Identifier: LGPL-3.0-or-later
from dataclasses import (
    replace,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    canonical_graph_from_neighbor_graph,
    validate_canonical_graph_shapes,
    validate_reciprocal_canonical_graph,
)

from .graph_checks import (
    edge_multiset,
    graph_system,
)

vesin_builder = pytest.importorskip("deepmd.execution.neighbor.vesin_graph_builder")
from deepmd.execution.neighbor.vesin_neighbor_list import (
    is_vesin_torch_available,
)
from deepmd.execution.neighbor.vesin_search import (
    VesinNeighborSearch,
)
from deepmd.infer.graph.verlet import (
    VerletCache,
)

pytestmark = pytest.mark.skipif(
    not is_vesin_torch_available(), reason="vesin[torch] not installed"
)


def test_vesin_empty_system():
    coord = torch.zeros((1, 0, 3), dtype=torch.float64)
    atype = torch.zeros((0,), dtype=torch.int64)
    ng = vesin_builder.build_neighbor_graph_vesin(coord, atype, None, 2.0)
    assert bool(ng.edge_mask.any()) is False  # only min_edges guard edges


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cached_graph_tracks_geometry_and_atom_changes(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    coord, atype, box = graph_system(True)
    coord = coord.reshape(1, 4, 3).to(device)
    atype = atype.to(device)
    box = box.reshape(1, 3, 3).to(device)
    search = VesinNeighborSearch(skin=1.0, sorted=True)
    for step in range(9):
        points = coord.clone()
        types = atype.clone()
        cell = box.clone()
        if step == 1:
            points[0, 1, 0] += 0.2
        elif step == 2:
            points[0, 1, 0] += 0.8
        elif step == 3:
            cell *= 1.15
        elif step == 4:
            cell = None
        elif step == 5:
            types[0, 1] = -1
        elif step == 6:
            points = torch.cat((points, points[:, :1] + 0.4), dim=1)
            types = torch.cat((types, types[:, :1]), dim=1)
        elif step == 7:
            cell[0, 0, 1] += 0.3
        elif step == 8:
            points[0, 1] += cell[0, 0]
        actual = vesin_builder.build_neighbor_graph_vesin(
            points, types, cell, 2.0, search=search, canonicalize=True
        )
        expected = build_neighbor_graph(points, types, cell, 2.0, canonicalize=True)
        assert edge_multiset(actual) == edge_multiset(expected)
        torch.testing.assert_close(actual.n_node, expected.n_node)
        assert actual.destination_sorted


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cached_search_preserves_earlier_autograd_inputs(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    coord, atype, box = graph_system(True)
    coord = coord.reshape(1, 4, 3).to(device).requires_grad_()
    atype = atype.to(device)
    box = box.reshape(1, 3, 3).to(device)
    search = VesinNeighborSearch(skin=1.0, sorted=True)
    graph = vesin_builder.build_neighbor_graph_vesin(
        coord, atype, box, 2.0, search=search
    )
    moved = coord.detach().clone()
    moved[0, 1, 0] += 0.3
    vesin_builder.build_neighbor_graph_vesin(moved, atype, box, 2.0, search=search)
    actual = torch.autograd.grad(graph.edge_vec.square().sum(), coord)[0]
    reference = build_neighbor_graph(coord, atype, box, 2.0)
    expected = torch.autograd.grad(reference.edge_vec.square().sum(), coord)[0]
    torch.testing.assert_close(actual, expected)


def test_cached_search_keeps_frames_independent() -> None:
    coord, atype, box = graph_system(True)
    coord = coord.unsqueeze(0).repeat(2, 1, 1)
    atype = atype.repeat(2, 1)
    box = box.unsqueeze(0).repeat(2, 1, 1)
    box[1] *= 1.5
    search = VesinNeighborSearch(skin=1.0, sorted=True)
    for _ in range(3):
        actual = vesin_builder.build_neighbor_graph_vesin(
            coord, atype, box, 2.0, search=search, canonicalize=True
        )
        expected = build_neighbor_graph(coord, atype, box, 2.0, canonicalize=True)
        assert edge_multiset(actual) == edge_multiset(expected)
        coord[1, 1, 0] += 0.2


@pytest.mark.parametrize("return_vectors", [False, True])
def test_cached_search_rebuilds_for_cell_contraction(return_vectors: bool) -> None:
    """Cell contraction includes images absent from the previous candidates."""
    from vesin_torch import (
        NeighborList,
    )

    points = torch.zeros((1, 3), dtype=torch.float64)
    cell = torch.diag(torch.tensor([2.35, 10.0, 10.0], dtype=torch.float64))
    other_cell = cell.clone()
    search = VesinNeighborSearch(skin=1.0)
    with mock.patch("vesin_torch.NeighborList", wraps=NeighborList) as constructor:
        for frame in (0, 1):
            ii, _, _ = search.compute(points, cell, 6.0, frame=frame)
            assert ii.numel() == 4
        search.compute(points, cell.clone(), 6.0)
        assert constructor.call_count == 2

        # The third image moves from 7.05 to 5.85 angstrom, crossing both
        # the old candidate radius (7.0) and the physical cutoff (6.0).
        cell[0, 0] = 1.95
        ii, jj, geometry = search.compute(
            points, cell, 6.0, return_vectors=return_vectors
        )
        assert ii.numel() == 6
        assert torch.count_nonzero(ii) == torch.count_nonzero(jj) == 0
        expected = torch.tensor([-3, -2, -1, 1, 2, 3], dtype=geometry.dtype)
        if return_vectors:
            expected *= cell[0, 0]
        torch.testing.assert_close(geometry[:, 0].sort().values, expected)
        assert torch.count_nonzero(geometry[:, 1:]) == 0
        assert constructor.call_count == 3

        ii, _, _ = search.compute(points, other_cell, 6.0, frame=1)
        assert ii.numel() == 4
        assert constructor.call_count == 3
        ii, _, _ = search.compute(points, None, 6.0)
        assert ii.numel() == 0
        ii, _, _ = search.compute(points, cell, 6.0)
        assert ii.numel() == 6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("periodic", "nloc", "nframes"),
    [
        (False, 0, 1),
        (True, 0, 2),
        (True, 1, 1),
        (False, 1, 2),
        (False, 4, 1),
        (True, 4, 1),
        (False, 4, 2),
        (True, 4, 2),
    ],
)
def test_canonical_vesin_matches_dense(
    device: str, periodic: bool, nloc: int, nframes: int
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    coord, atype, box = graph_system(periodic)
    coord = coord[:nloc].unsqueeze(0).repeat(nframes, 1, 1).to(device)
    atype = atype[:, :nloc].repeat(nframes, 1).to(device)
    box = box.unsqueeze(0).repeat(nframes, 1, 1).to(device) if periodic else None
    if nloc == 4:
        atype[0, 1] = -1
    # Sorted frame blocks remain destination-major after masking and offsets.
    search = VesinNeighborSearch(skin=1.0, sorted=nframes > 1)
    for step in range(3 if nloc else 1):
        points = coord.clone()
        if nloc:
            points[-1, 0, 0] += step * 0.3
        actual = vesin_builder.build_canonical_graph_vesin(
            points, box, 2.0, search, node_mask=atype >= 0 if nloc == 4 else None
        )
        reference = build_neighbor_graph(points, atype, box, 2.0, canonicalize=True)
        expected = canonical_graph_from_neighbor_graph(
            replace(reference, n_local=reference.n_node)
        )
        validate_canonical_graph_shapes(actual, nframes * nloc)
        torch.testing.assert_close(actual.n_node, expected.n_node)
        torch.testing.assert_close(
            actual.destination_row_ptr, expected.destination_row_ptr
        )
        torch.testing.assert_close(actual.source_row_ptr, expected.source_row_ptr)
        payloads = []
        for graph in (actual, expected):
            edge_count = int(graph.destination_row_ptr[-1])
            destination = torch.repeat_interleave(
                torch.arange(nframes * nloc, device=device),
                graph.destination_row_ptr.diff(),
            )
            values = (
                torch.cat(
                    (
                        destination[:, None],
                        graph.source[:edge_count].to(torch.int64)[:, None],
                        graph.edge_vec[:edge_count],
                    ),
                    dim=1,
                )
                .cpu()
                .numpy()
            )
            order = np.lexsort(values[:, ::-1].T)
            payloads.append(values[order])
        np.testing.assert_allclose(*payloads, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("return_vectors", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cached_search_handles_empty_nonempty_transition(
    device: str, return_vectors: bool
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    search = VesinNeighborSearch(skin=1.0)
    for distance in (8.0, 0.8, 8.0):
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]],
            dtype=torch.float64,
            device=device,
        )
        ii, jj, geometry = search.compute(
            positions, None, 2.0, return_vectors=return_vectors
        )
        assert ii.numel() == (2 if distance < 2.0 else 0)
        expected = positions[jj] - positions[ii] if return_vectors else geometry * 0
        torch.testing.assert_close(geometry, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_verlet_image_motion_and_source_order(device: str) -> None:
    """Strain admits a new image only after the cached shell becomes unsafe."""
    if not VerletCache.supports("vesin", torch.device(device)) or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        pytest.skip("The requested Verlet search is unavailable")
    cache = VerletCache(6.0, 1.0, torch.device(device))
    cell = np.array([[2.35, 0.0, 0.0], [0.3, 12.0, 0.0], [0.4, 0.5, 13.0]])
    points = np.array([[0.0, 0.0, 0.0], [0.3, 5.9, 0.4], [1.1, 9.0, 1.2]])
    for i, length in enumerate((2.35, 2.31, 1.95)):
        cell[0, 0] = length
        pairs = cache.update(points, cell, None, i > 0)
        assert pairs is not None
        graph = pairs.compact(i > 0)
        validate_canonical_graph_shapes(graph, len(points))
        validate_reciprocal_canonical_graph(graph)
        count = int(graph.destination_row_ptr[-1])
        source = graph.source[:count].long()
        if i:
            torch.testing.assert_close(
                graph.source_order[:count], source.argsort(stable=True)
            )
            torch.testing.assert_close(
                graph.source_row_ptr.diff(), source.bincount(minlength=len(points))
            )
        row = source[: graph.destination_row_ptr[1].item()]
        assert (row == 0).sum() == (6 if i == 2 else 4)
        assert cache.reference_cell[0, 0] == (1.95 if i == 2 else 2.35)
    isolated = cache.update(points[:1], None, None, True).compact(True)
    assert isolated.source.shape == (2,)
    assert isolated.destination_row_ptr.tolist() == [0, 0]
