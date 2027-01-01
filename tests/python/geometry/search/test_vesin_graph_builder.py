# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    validate_canonical_graph_shapes,
)
from deepmd.execution.neighbor.vesin import graph as vesin_builder
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
    is_vesin_torch_available,
)

from .graph_checks import (
    assert_canonical_edges,
    edge_multiset,
    graph_system,
)


def _requires_vesin(device: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        not is_vesin_torch_available(device), reason=f"Vesin unavailable on {device}"
    )


_DEVICES = [
    pytest.param("cpu", marks=(pytest.mark.cpu_ci, _requires_vesin("cpu"))),
    pytest.param("cuda", marks=(pytest.mark.cuda_ci, _requires_vesin("cuda"))),
]


@pytest.mark.cpu_ci
@_requires_vesin("cpu")
def test_vesin_empty_system() -> None:
    coord = torch.zeros((1, 0, 3), dtype=torch.float64)
    atype = torch.zeros((0,), dtype=torch.int64)
    ng = vesin_builder.build_neighbor_graph_vesin(coord, atype, None, 2.0)
    assert ng.edge_index.shape == (2, 0)


@pytest.mark.parametrize("device", _DEVICES)
def test_cached_graph_tracks_geometry_and_atom_changes(device: str) -> None:
    from vesin_torch import (
        NeighborList,
    )

    coord, atype, box = graph_system(True)
    coord = coord.reshape(1, 4, 3).to(device)
    atype = atype.to(device)
    box = box.reshape(1, 3, 3).numpy()
    search = VesinNeighborSearch(skin=1.0, sorted=True)

    with mock.patch("vesin_torch.NeighborList", wraps=NeighborList) as constructor:
        for step in range(9):
            points = coord.clone()
            types = atype.clone()
            host = box.copy()
            if step == 1:
                points[0, 1, 0] += 0.2
            elif step == 2:
                points[0, 1, 0] += 0.8
            elif step == 3:
                host *= 1.15
            elif step == 4:
                host = None
            elif step == 5:
                types[0, 1] = -1
            elif step == 6:
                points = torch.cat((points, points[:, :1] + 0.4), dim=1)
                types = torch.cat((types, types[:, :1]), dim=1)
            elif step == 7:
                host[0, 0, 1] += 0.3
            cell = search.upload_cells(host, points.device)
            if step == 8:
                points[0, 1] += cell[0, 0]
            actual = vesin_builder.build_neighbor_graph_vesin(
                points, types, cell, 2.0, search=search, canonicalize=True
            )
            if step <= 2:
                assert constructor.call_count == 1
            elif step == 3:
                assert constructor.call_count == 2
            assert constructor.call_args.kwargs["skin"] == 1.0
            expected = build_neighbor_graph(points, types, cell, 2.0, canonicalize=True)
            assert edge_multiset(actual) == edge_multiset(expected)
            torch.testing.assert_close(actual.n_node, expected.n_node)
            assert actual.destination_sorted


@pytest.mark.parametrize("device", _DEVICES)
def test_cached_search_preserves_earlier_autograd_inputs(device: str) -> None:
    coord, atype, box = graph_system(True)
    coord = coord.reshape(1, 4, 3).to(device).requires_grad_()
    atype = atype.to(device)
    search = VesinNeighborSearch(skin=1.0, sorted=True)
    box = search.upload_cells(box.reshape(1, 3, 3).numpy(), coord.device)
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


@pytest.mark.cpu_ci
@_requires_vesin("cpu")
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
@pytest.mark.cpu_ci
@_requires_vesin("cpu")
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


@pytest.mark.parametrize("device", _DEVICES)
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
    coord, atype, box = graph_system(periodic)
    coord = coord[:nloc].unsqueeze(0).repeat(nframes, 1, 1).to(device)
    atype = atype[:, :nloc].repeat(nframes, 1).to(device)
    box = box.unsqueeze(0).repeat(nframes, 1, 1).to(device) if periodic else None
    if nloc == 4:
        atype[0, 1] = -1
        if periodic and nframes == 2:
            # The pair crosses more cells than a signed 32-bit lattice index can encode.
            box[0] = 8 * torch.eye(3, dtype=coord.dtype, device=device)
            coord[0, 0] = coord.new_tensor([-8589934592, 0, 0])
            coord[0, 2] = coord.new_tensor([8589934592.25, 0, 0])
    # Sorted frame blocks remain destination-major after masking and offsets.
    search = VesinNeighborSearch(skin=1.0, sorted=nframes > 1)
    for step in range(3 if nloc else 1):
        points = coord.clone()
        if nloc:
            points[-1, 0, 0] += step * 0.3
        with mock.patch.object(search, "compute", wraps=search.compute) as compute:
            actual = vesin_builder.build_canonical_graph_vesin(
                points, box, 2.0, search, node_mask=atype >= 0 if nloc == 4 else None
            )
        assert [len(call.args[0]) for call in compute.call_args_list] == [
            count for count in (atype >= 0).sum(1).tolist() if count
        ]
        reference = build_neighbor_graph(points, atype, box, 2.0, canonicalize=True)
        validate_canonical_graph_shapes(actual, nframes * nloc)
        torch.testing.assert_close(actual.n_node, reference.n_node)
        source, center = reference.edge_index[:, reference.edge_mask]
        assert_canonical_edges(
            actual,
            center,
            source,
            reference.edge_vec[reference.edge_mask],
            tolerance=1e-6,
        )


@pytest.mark.parametrize("return_vectors", [False, True])
@pytest.mark.parametrize("device", _DEVICES)
def test_cached_search_handles_empty_nonempty_transition(
    device: str, return_vectors: bool
) -> None:
    search = VesinNeighborSearch(skin=1.0)
    # Distinct atoms at the same position still form a directed pair.
    for distance in (8.0, 0.8, 0.0, 8.0):
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]],
            dtype=torch.float64,
            device=device,
        )
        ii, jj, geometry = search.compute(
            positions, None, 2.0, return_vectors=return_vectors
        )
        centers = torch.tensor(
            [0, 1] if distance < 2.0 else [], dtype=torch.int64, device=device
        )
        order = torch.argsort(ii)
        torch.testing.assert_close(ii[order], centers)
        torch.testing.assert_close(jj[order], 1 - centers)
        shifts = centers.new_zeros((len(centers), 3))
        expected = shifts
        if return_vectors:
            expected = shifts.to(dtype=positions.dtype)
            if distance < 2.0:
                expected[:, 0] = positions.new_tensor([distance, -distance])
        torch.testing.assert_close(geometry[order], expected)


@pytest.mark.cuda_ci
@_requires_vesin("cuda")
def test_independent_device_cell_disables_verlet_skin() -> None:
    """A CUDA cell without a host mirror requires an exact-cutoff search."""
    from vesin_torch import (
        NeighborList,
    )

    points, types, box = graph_system(True)
    points, types = points[None].cuda(), types.cuda()
    search = VesinNeighborSearch(skin=1.0)
    cell = search.upload_cells(box[None].numpy(), points.device).clone()
    with mock.patch("vesin_torch.NeighborList", wraps=NeighborList) as constructor:
        actual = vesin_builder.build_neighbor_graph_vesin(
            points, types, cell, 2.0, search=search
        )
    assert constructor.call_args.kwargs["skin"] == 0.0
    expected = build_neighbor_graph(points, types, cell, 2.0)
    assert edge_multiset(actual) == edge_multiset(expected)
