# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare full-cutoff searches on the same geometry and active edge rows."""

from collections.abc import (
    Callable,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.search import cell_list as cell_graph_builder
from deepmd.execution.search import nvalchemi_matrix as nv_graph_builder
from deepmd.execution.search import vesin as vesin_graph_builder
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.execution.search.method import (
    build_neighbor_graph_for_method,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.vesin import (
    is_vesin_torch_available,
)
from tests.cases.data.graphs import (
    graph_system,
)
from tests.support.execution.edges import (
    assert_csr_consistent,
    edge_multiset,
)

requires_nv = pytest.mark.skipif(
    not is_nv_available("cuda"),
    reason="CUDA and nvalchemi-toolkit-ops are required",
)
requires_cell = pytest.mark.skipif(
    not cell_graph_builder.is_cell_search_available(),
    reason="The native CPU cell-list search is unavailable",
)


searches = pytest.mark.parametrize(
    ("build", "device"),
    [
        pytest.param(
            cell_graph_builder.build_neighbor_graph_cell,
            "cpu",
            marks=(pytest.mark.native_cpu_ci, requires_cell),
            id="cell",
        ),
        pytest.param(
            vesin_graph_builder.build_neighbor_graph_vesin,
            "cpu",
            marks=(
                pytest.mark.cpu_ci,
                pytest.mark.skipif(
                    not is_vesin_torch_available(), reason="Vesin is unavailable"
                ),
            ),
            id="vesin",
        ),
        pytest.param(
            nv_graph_builder.build_neighbor_graph_nv,
            "cuda",
            marks=(pytest.mark.cuda_ci, requires_nv),
            id="nv",
        ),
    ],
)


@pytest.mark.native_cpu_ci
@requires_cell
def test_cell_pair_identity() -> None:
    """Only the unshifted image of the same atom is a self pair."""
    xyz = torch.zeros((3, 3), dtype=torch.float64)
    xyz[2, 0] = 5e-6
    types = torch.zeros(3, dtype=torch.int64)
    for graph in (
        cell_graph_builder.build_neighbor_graph_cell(xyz[None], types[None], None, 4.0),
        cell_graph_builder.build_neighbor_graph_fused(xyz, types, None, 4.0),
    ):
        assert edge_multiset(graph) == [
            (i, j, tuple((xyz[i] - xyz[j]).tolist()))
            for i in range(3)
            for j in range(3)
            if i != j
        ]

    # The second image along x lies just inside the cutoff. Rounding the
    # search reach down to one cell loses this pair in both directions.
    box = torch.eye(3, dtype=xyz.dtype) * 32
    xyz[0, :2] = xyz.new_tensor([32 - 2**-37, 2**-16])
    dst, src, shifts = cell_graph_builder.cell_search_ijs(xyz[:2], box, 32 + 2**-36)
    assert [2, 0, 0] in shifts[(dst == 0) & (src == 1)].tolist()
    assert [-2, 0, 0] in shifts[(dst == 1) & (src == 0)].tolist()
    assert [1, 0, 0] in shifts[(dst == 0) & (src == 0)].tolist()

    # Selection and reconstruction use the same Cartesian cutoff, even at
    # bin boundaries and when the relative image exceeds a signed int32.
    pair = xyz.new_zeros(2, 3)
    for left, right, width, cutoff, distance in (
        (1.0, 3.0, 10, 2, 2.0),
        (4.3, np.nextafter(10.3, 0.0), 20, 6, np.nextafter(6.0, 0.0)),
        (np.nextafter(2.0, 0.0), 4.0, 10, 2, 2.0),
        (-(2**33), 2**33 + 0.25, 8, 1, 0.25),
    ):
        pair[:, 0] = pair.new_tensor([left, right])
        cell = pair.new_tensor([width, 1.5 * cutoff, 1.5 * cutoff]).diag()
        dst, src, shifts = cell_graph_builder.cell_search_ijs(pair, cell, cutoff)
        vectors = pair[src] - pair[dst] + shifts.to(pair) @ cell
        assert vectors[:, 0].tolist() == [distance, -distance]
        fused = cell_graph_builder.build_neighbor_graph_fused(
            pair, types[:2], cell, cutoff
        )
        assert torch.equal(fused.edge_vec[fused.edge_mask], vectors)

    # At this FP32 origin, adding an image tilt to the position loses
    # information. Each signed translation must survive exactly once.
    point = torch.full((1, 3), 2**22, dtype=torch.float32)
    cell = point.new_tensor([[4, 0, 0], [0, 0.75, 0], [0.1875, -0.5, 1.25]])
    dst, src, shifts = cell_graph_builder.cell_search_ijs(point, cell, 1.85)
    expected = [
        [0, j, k]
        for j in range(-2, 3)
        for k in range(-1, 2)
        if 0 < (0.1875 * k) ** 2 + (0.75 * j - 0.5 * k) ** 2 + (1.25 * k) ** 2 < 1.85**2
    ]
    assert not dst.any() and not src.any()
    assert sorted(shifts.tolist()) == expected

    for count in (0, 1):
        graph = cell_graph_builder.build_neighbor_graph_fused(
            pair[:count], types[:count], None, 2.0
        )
        assert graph.edge_index.shape == (2, 2 * count)
        assert not graph.edge_mask.any()
        assert not graph.edge_index.any()
        assert not graph.edge_vec.any()


@pytest.mark.native_cpu_ci
@requires_cell
def test_cell_cutoff_preserves_cartesian_endpoints_across_frames() -> None:
    """Raw Cartesian candidates and wrapped physical displacements round differently."""
    for frames, width in ((1, 2), (2, 2), (1, 3)):
        coord = torch.zeros((frames, width, 3), dtype=torch.float64)
        coord[:, 0, 0] = 1.0 - 2**-51
        coord[:, 1, 0] = 13.0
        coord.requires_grad_()
        types = torch.zeros((frames, width), dtype=torch.int64)
        types[:, 2:] = -1
        box = (
            (10 * torch.eye(3, dtype=coord.dtype)).repeat(frames, 1, 1).requires_grad_()
        )
        # On the supplied endpoints the difference rounds to exactly 12
        # before subtracting the lattice vector of length 10.
        for points, cell in zip(coord, box, strict=True):
            dst, src, shifts = cell_graph_builder.cell_search_ijs(points[:2], cell, 2.0)
            raw = points[src] - points[dst] + shifts.to(points) @ cell
            assert dst.tolist() == [0, 1] and src.tolist() == [1, 0]
            assert raw[:, 0].tolist() == [2.0, -2.0]

        # Wrapping 13 to 3 first gives 2 + 2**-51, outside the closed ball.
        outside = build_neighbor_graph_for_method(
            "cell", coord, types, box, 2.0, None, canonicalize=True
        )
        assert not outside.edge_mask.any()
        coord = coord.detach().clone()
        coord[:, 0, 0] = 1.0
        coord.requires_grad_()
        graph = build_neighbor_graph_for_method(
            "cell", coord, types, box, 2.0, None, canonicalize=True
        )
        assert edge_multiset(graph) == [
            (start + i, start + 1 - i, (2.0 if i else -2.0, 0.0, 0.0))
            for start in range(0, frames * width, width)
            for i in (0, 1)
        ]
        if frames > 1 or width > 2:
            gradient, strain = torch.autograd.grad(
                graph.edge_vec[graph.edge_mask].square().sum(), (coord, box)
            )
            assert gradient[:, :2, 0].tolist() == [[-8.0, 8.0]] * frames
            assert strain[:, 0, 0].tolist() == [-8.0] * frames


@searches
@pytest.mark.parametrize(
    ("periodic", "exclude", "layout"),
    [
        (False, False, "plain"),
        (True, False, "canonical"),
        (False, True, "plain"),
        (True, True, "views"),
        (False, True, "compact"),
        (True, True, "canonical"),
    ],
)
def test_image_edges_and_derivatives(
    build: Callable[..., NeighborGraph],
    device: str,
    periodic: bool,
    exclude: bool,
    layout: str,
) -> None:
    """Check multiplicities, padding, pair exclusions, CSR views and gradients."""
    coord, atype, box = graph_system(periodic)
    coord = coord.reshape(1, 4, 3).to(device)
    atype = atype.to(device)
    if periodic:
        # A virtual copy coinciding with a real atom cannot enter either endpoint.
        coord = torch.cat((coord, coord[:, :1]), dim=1)
        atype = torch.cat((atype, atype.new_tensor([[-1]])), dim=1)
        box = box.reshape(1, 3, 3).to(device).requires_grad_()
    coord.requires_grad_()
    pairs = PairExclusions(2, [(0, 1)]) if exclude else None
    dense = build_neighbor_graph(coord, atype, box, 2.0)
    expected = dense
    if exclude:
        src, dst = dense.edge_index
        types = atype.reshape(-1)
        expected = dense.mask_edges(types[src] == types[dst])
        assert expected.edge_mask.sum() < dense.edge_mask.sum()
    actual = build(
        coord,
        atype,
        box,
        2.0,
        pair_excl=pairs,
        with_csr=layout != "plain",
        canonicalize=layout == "canonical",
        compact=layout == "compact",
    )
    assert actual.edge_index.device == actual.edge_vec.device == coord.device
    assert edge_multiset(actual) == edge_multiset(expected)
    assert torch.all(atype.reshape(-1)[actual.edge_index[:, actual.edge_mask]] >= 0)
    if layout != "plain":
        assert_csr_consistent(actual)
        if layout == "canonical":
            assert actual.destination_sorted
        elif build is cell_graph_builder.build_neighbor_graph_cell:
            assert actual.destination_sorted == (layout == "compact")
        if layout == "compact":
            assert actual.edge_mask.all()
    if periodic:
        gradient = torch.autograd.grad(
            actual.edge_vec[actual.edge_mask].square().sum(), (coord, box)
        )
        reference = torch.autograd.grad(
            expected.edge_vec[expected.edge_mask].square().sum(), (coord, box)
        )
        assert all(component.any() for component in reference)
        torch.testing.assert_close(gradient, reference)


@searches
def test_translated_periodic_pair(
    build: Callable[..., NeighborGraph], device: str
) -> None:
    coord = torch.tensor(
        [[[0.25, 0, 0], [8388609, 0, 0]]], device=device, dtype=torch.float32
    )
    box = 8 * torch.eye(3, device=device, dtype=coord.dtype)[None]
    types = torch.zeros((1, 2), dtype=torch.int64, device=device)
    graph = build(coord, types, box, 1.1)
    assert edge_multiset(graph) == [(0, 1, (-0.75, 0, 0)), (1, 0, (0.75, 0, 0))]


@searches
def test_flattened_frames(build: Callable[..., NeighborGraph], device: str) -> None:
    """Flattening Cartesian coordinates preserves independent frame neighborhoods."""
    dev = torch.device(device)
    rng = np.random.default_rng(0)
    coord = torch.tensor(
        rng.random((3, 5, 3)) * 3.0, dtype=torch.float64, device=dev
    ).reshape(3, -1)
    box = (
        (torch.eye(3, dtype=torch.float64, device=dev) * 4.0)
        .reshape(1, 3, 3)
        .repeat(3, 1, 1)
    )
    atype = torch.tensor(
        [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 0, 1, 1, 0]],
        dtype=torch.int64,
        device=dev,
    )
    ng_ref = build_neighbor_graph(coord, atype, box, 2.0)
    ng = build(coord, atype, box, 2.0)
    torch.testing.assert_close(ng.n_node, ng_ref.n_node)
    assert edge_multiset(ng) == edge_multiset(ng_ref)


@pytest.mark.native_cpu_ci
@requires_cell
def test_cell_projection_and_image_limits() -> None:
    """Check directed pairs near bin boundaries and lattice size limits."""
    search = cell_graph_builder.cell_search_ijs

    def check_pair(xyz: torch.Tensor, cell: torch.Tensor, cutoff: float) -> None:
        centers, sources, images = search(xyz, cell, cutoff)
        assert centers.tolist() == [0, 1] and sources.tolist() == [1, 0]
        assert images.tolist() == [[0, 0, 0], [0, 0, 0]]

    # A skew-cell projection loses precision near a search-bin boundary.
    xyz = torch.tensor(
        [
            [233.97421356237317, 231.1457864376269, 2],
            [234.68132034355969, 230.43867965644034, 2],
        ],
        dtype=torch.float64,
    )
    cell = xyz.new_tensor(
        [[174.53553390593282, 167.46446609406718, 0], [171, 171, 0], [0, 0, 5.1]]
    )
    check_pair(xyz, cell, np.nextafter(1.0, 2.0))

    # More than INT_MAX cutoff-sized bins surround a single nearby pair.
    axis = torch.eye(3, dtype=xyz.dtype)
    check_pair(xyz.new_tensor([[0, 0, 0], [1, 0, 0]]), 8400 * axis, 6.0)
    # Fractional projection can put the endpoints just inside the cutoff
    # on opposite sides of two consecutive bin faces.
    check_pair(
        xyz.new_tensor([[48.000000000000007, 3, 3], [54, 3, 3]]),
        xyz.new_tensor([294.00000000000006, 12.2, 12.2]).diag(),
        6.0,
    )

    # The lattice is a frame property, including for an empty frame.
    with pytest.raises(RuntimeError, match="invertible lattice"):
        search(xyz[:0], torch.zeros_like(cell), 1.0)
    unresolved = torch.tensor(
        [[1e9, 1e9, 0], [1e9, 1e9 + 128, 0], [0, 0, 10]], dtype=torch.float32
    )
    with pytest.raises(RuntimeError, match="invertible lattice"):
        search(xyz[:1].float(), unresolved, 1.0)

    # Bound the image search before enumerating any bin or allocating edges.
    with pytest.raises(RuntimeError, match="image range exceeds int32"):
        search(xyz, axis, 2**31)
    # Each reach fits independently, but their Cartesian product does not.
    with pytest.raises(RuntimeError, match="image range exceeds int32"):
        search(xyz, axis / 2048, 1.0)
    distant = xyz.new_tensor([[2**62, 0, 0], [-(2**62), 0, 0]])
    with pytest.raises(RuntimeError, match="image differences exceed int64"):
        search(distant, axis, 1.0)
