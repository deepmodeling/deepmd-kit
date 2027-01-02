# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry, image selection and derivatives of ASE neighbor searches."""

import numpy as np
import pytest

pytest.importorskip("ase")
from ase.neighborlist import (
    NewPrimitiveNeighborList,
)

from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.execution.search.ase import (
    ase_candidates,
    build_neighbor_graph_ase,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)


def test_packed_frame_offsets_and_images() -> None:
    """Edges cannot span frames, even for overlapping Cartesian coordinates."""
    xyz = np.zeros((5, 3))
    types = np.array([0, 0, 0, 0, -1])
    boxes = np.array([np.eye(3) * length for length in (2, 4, 3)])
    for cell, x, sign in (
        (None, [0.1, 0.3, 0.1, 0.4, 0.2], 1),
        (boxes, [0.1, 1.9, 0.1, 2.8, 0.2], -1),
    ):
        xyz[:, 0] = x
        graph = build_neighbor_graph_ase(
            xyz, types, cell, 0.5, n_node=np.array([2, 0, 3]), canonicalize=True
        )
        np.testing.assert_array_equal(graph.n_node, [2, 0, 3])
        np.testing.assert_array_equal(
            graph.edge_index[:, graph.edge_mask], [[1, 0, 3, 2], [0, 1, 2, 3]]
        )
        vectors = np.zeros((4, 3))
        vectors[:, 0] = sign * np.array([0.2, -0.2, 0.3, -0.3])
        np.testing.assert_allclose(graph.edge_vec[graph.edge_mask], vectors)
        for ptr in (graph.destination_row_ptr, graph.source_row_ptr):
            np.testing.assert_array_equal(ptr, [0, 1, 2, 3, 4, 4])
        np.testing.assert_array_equal(graph.source_order[:4], [1, 0, 3, 2])


def test_packed_invalid_axes() -> None:
    for counts, types in [
        (None, [0, 0]),
        ([-1, 3], [0, 0]),
        ([1], [0, 0]),
        ([2.0], [0, 0]),
        ([[2]], [0, 0]),
        ([2], [0]),
    ]:
        with pytest.raises(ValueError):
            build_neighbor_graph_ase(
                np.zeros((2, 3)),
                np.asarray(types),
                None,
                0.5,
                n_node=None if counts is None else np.asarray(counts),
            )
    with pytest.raises(ValueError, match="n_node"):
        build_neighbor_graph_ase(
            np.empty((0, 3)),
            np.empty(0, dtype=np.int64),
            None,
            1.0,
            n_node=np.array([2**63, 2**63], dtype=np.uint64),
        )


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_virtual_atoms_and_exclusions(backend: str) -> None:
    """Virtual sites are absent from both endpoints before pair exclusion."""
    asarray = (
        np.asarray if backend == "numpy" else pytest.importorskip("torch").as_tensor
    )
    types = asarray([-3, 0, 1])
    coord = asarray(np.arange(9, dtype=float).reshape(3, 3) / 10)
    exclude = PairExclusions(2, [(0, 1)])
    for positions, atype, counts, edges in (
        (coord[:1], types[:1], asarray([1]), 0),
        (coord, types, asarray([3]), 2),
        (coord[None], types[None], None, 2),
    ):
        native = build_neighbor_graph_ase(positions, atype, None, 1.0, n_node=counts)
        masked = build_neighbor_graph_ase(
            positions, atype, None, 1.0, pair_excl=exclude, n_node=counts
        )
        assert native.edge_mask.sum().item() == edges
        assert not masked.edge_mask.any()


def test_empty_graphs() -> None:
    """Empty frames preserve valid CSR pointers and packed node offsets."""
    dst, src, images, shifts, distance = ase_candidates(
        NewPrimitiveNeighborList(1.0),
        np.empty((0, 3)),
        np.empty(0, dtype=int),
        None,
        1.0,
    )
    assert images.shape == shifts.shape == (0, 3)
    assert src.shape == dst.shape == distance.shape == (0,)
    for packed in (False, True):
        shape = (0,) if packed else (2, 0)
        graph = build_neighbor_graph_ase(
            np.empty((*shape, 3)),
            np.empty(shape, dtype=int),
            None,
            1.0,
            n_node=np.array([0, 0]) if packed else None,
            pair_excl=PairExclusions(2, exclude_types=[(0, 1)]),
            compact=packed,
            canonicalize=True,
        )
        assert not graph.edge_mask.any()
        np.testing.assert_array_equal(graph.destination_row_ptr, [0])
        np.testing.assert_array_equal(graph.source_row_ptr, [0])


def test_empty_packed_torch_frame() -> None:
    torch = pytest.importorskip("torch")
    for size in (0, 2):
        counts = torch.tensor([0, size])
        graph = build_neighbor_graph_ase(
            torch.zeros((size, 3)),
            torch.zeros(size, dtype=torch.int64),
            None,
            1.0,
            n_node=counts,
            canonicalize=True,
        )
        torch.testing.assert_close(graph.n_node, counts)
        assert graph.edge_mask.sum().item() == size
        for ptr in (graph.destination_row_ptr, graph.source_row_ptr):
            torch.testing.assert_close(ptr, torch.arange(size + 1), check_dtype=False)


def test_full_neighbors_match_dense_search() -> None:
    """Compare every edge including ownership, image displacement and multiplicity."""
    coord = np.random.default_rng(5).normal(size=(1, 8, 3)) * 2.0
    types = np.array([[0, 1, -1, 0, 1, -1, 0, 1]], dtype=np.int64)
    for box in (None, np.eye(3)[None] * 8.0):
        records = []
        for builder in (build_neighbor_graph_ase, build_neighbor_graph):
            graph = builder(coord, types, box, rcut=4.0)
            edges = graph.edge_index[:, graph.edge_mask].T
            assert np.all(types.ravel()[edges] >= 0)
            vectors = graph.edge_vec[graph.edge_mask]
            records.append(sorted(map(tuple, np.column_stack((edges, vectors)))))
        np.testing.assert_allclose(*records, rtol=0, atol=1e-12)


def test_full_neighbor_cutoff() -> None:
    """ASE uses a strict radius and the full graph includes the cutoff."""
    from ase.neighborlist import (
        primitive_neighbor_list,
    )

    pair_index = np.array([[2, 0], [0, 2]])
    types = np.tile([0, 1, 1], (3, 1))
    # At x=7 in a cell of length 13, one FP32 step in x is one step in
    # image distance at 6. At x=10 the coordinate spacing doubles.
    for dtype, length in ((np.float64, None), (np.float32, 13), (np.float32, 16)):
        periodic = length is not None
        box = np.eye(3, dtype=dtype) * (length or 16)
        cell = np.tile(box, (3, 1, 1)) if periodic else None
        x = dtype(length - 6 if periodic else 6)
        sign = -1 if periodic else 1
        coords = np.zeros((3, 9), dtype=dtype)
        coords[:, 3] = 1
        coords[:, 6] = [
            np.nextafter(x, dtype(x - sign)),
            x,
            np.nextafter(x, dtype(x + sign)),
        ]
        vectors = np.zeros((4, 3), dtype=dtype)
        dx = coords[0, 6] - box[0, 0] if periodic else coords[0, 6]
        vectors[:, 0] = [dx, -dx, sign * 6, -sign * 6]

        for frame, positions in enumerate(coords):
            dst, src, disp = primitive_neighbor_list(
                "ijD", [periodic] * 3, box, positions.reshape(3, 3), 6.0
            )
            pair = np.abs(src - dst) == 2
            count = 2 if frame == 0 else 0
            np.testing.assert_array_equal([src[pair], dst[pair]], pair_index[:, :count])
            np.testing.assert_array_equal(disp[pair], vectors[:count])

        graph = build_neighbor_graph_ase(coords, types, cell, rcut=6.0)
        src, dst = graph.edge_index
        endpoints = graph.edge_mask & (np.abs(src - dst) == 2)
        np.testing.assert_array_equal(
            graph.edge_index[:, endpoints], [[2, 0, 5, 3], [0, 2, 3, 5]]
        )
        np.testing.assert_array_equal(graph.edge_vec[endpoints], vectors)


def test_ase_reuses_complete_neighborhoods() -> None:
    """Cached images retain ASE row order and screen current distances."""

    def neighbors(
        search: NewPrimitiveNeighborList,
        positions: np.ndarray,
        types: np.ndarray,
        cell: np.ndarray | None = None,
    ) -> np.ndarray:
        dst, src, _, _, distance = ase_candidates(search, positions, types, cell, 2.0)
        return np.stack((dst, src))[:, np.isfinite(distance)]

    nl = NewPrimitiveNeighborList(2.0, skin=0.3)
    coords = np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]])
    types = np.array([0, -1, 0])
    nl.update(np.zeros(3, dtype=bool), np.zeros((3, 3)), coords)
    np.testing.assert_array_equal(neighbors(nl, coords, types), [[0, 2], [2, 0]])

    # A nonfinite placeholder must not hide the real pair's displacement
    # or pin the owner IDs to the columns used for the previous search.
    coords[:, 0] = [np.nan, 0, 4]
    types = np.array([-1, 0, 0])
    assert neighbors(nl, coords, types).shape == (2, 0)
    coords[:, 0] = [0, 0, 0.5]
    np.testing.assert_array_equal(neighbors(nl, coords, types), [[1, 2], [2, 1]])
    types = np.array([0, -1, 0])
    np.testing.assert_array_equal(neighbors(nl, coords, types), [[0, 2], [2, 0]])
    assert neighbors(nl, coords, np.full(3, -1)).shape == (2, 0)

    # Both atoms can move within the skin and close a gap larger than it.
    pair = np.array([[0.0, 0, 0], [2.4, 0, 0]])
    types = np.array([0, 0])
    assert neighbors(nl, pair, types).shape == (2, 0)
    builds = nl.nupdates
    pair[:, 0] += [0.25, -0.25]
    np.testing.assert_array_equal(neighbors(nl, pair, types), [[0, 1], [1, 0]])
    assert nl.nupdates == builds

    # Evaluators supply Cartesian positions even when the caller configured
    # ASE for fractional coordinates.
    scaled = NewPrimitiveNeighborList(2.0, skin=0.1, use_scaled_positions=True)
    pair = np.array([[1.0, 0.0, 0.0], [1.8, 0.0, 0.0]])
    np.testing.assert_array_equal(
        neighbors(scaled, pair, types, np.eye(3) * 5), [[0, 1], [1, 0]]
    )

    # With fewer pairs than atoms, ASE sorting may interleave centers.
    sparse = np.zeros((8, 3))
    sparse[:, 0] = [0, 5, 5.25, 15, 20, 25, 30, 0.25]
    nl = NewPrimitiveNeighborList(2.0, sorted=True)
    np.testing.assert_array_equal(
        neighbors(nl, sparse, np.zeros(8, dtype=int)), [[0, 1, 2, 7], [7, 2, 1, 0]]
    )


def test_bounded_ase_distance_ties() -> None:
    """The last slot follows image and owner order across ASE list rebuilds."""
    from deepmd.atomistic.cell import (
        normalize_coord,
    )
    from deepmd.atomistic.neighbors import (
        ImageEdges,
    )
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        BoundedGeometry,
        select_images,
    )

    search = NewPrimitiveNeighborList(1.0, skin=0.1)

    def selected(
        points: np.ndarray,
        types: np.ndarray,
        box: np.ndarray,
        cutoff: float,
        limit: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        centers = normalize_coord(points, box)[0]
        dst, src, images, shifts, _ = ase_candidates(
            search, centers, types[0], box[0], cutoff
        )
        graph = select_images(
            ImageEdges(centers, dst, src, images, shifts),
            types,
            box,
            cutoff,
            None,
            BoundedGeometry(cutoff, (limit,), True),
            None,
        )
        return graph.edge_index[0], graph.edge_index[1], graph.edge_vec

    types = np.array([[0, 1, 0, 1, 0]])
    box = np.diag([9.0, 8.0, 7.0])[None]
    coords = np.array([[0, 0, 0], [0, 0.45, 0], [0, 0, 0.75], [1, 0, 0], [-1, 0, 0]])
    # At x=2 and x=3 both tied atoms are local. At x=8 atom 3 is an
    # image, so local atom 4 precedes it despite its larger owner index.
    for shift, dx, last in (
        (2, 0, 3),
        (3, 0, 3),
        (3, -(2**-20), 3),
        (3, 2**-20, 4),
        (8, 0, 4),
    ):
        positions = coords[None] + shift
        positions[0, 3, 0] += dx
        src, dst, vectors = selected(positions, types, box, 3.0, 3)
        expected = build_bounded_graph(
            positions, types, box, 3.0, 3, edge_dtype=positions.dtype
        )
        np.testing.assert_array_equal(src[dst == 0], [1, 2, last])
        np.testing.assert_array_equal([src, dst], expected.edge_index)
        np.testing.assert_array_equal(vectors, expected.edge_vec)

    # Each row has six equidistant self-images. The four single-axis
    # translations precede the two diagonals in integer shell order.
    a, b, c = np.array([[1, 1, 0], [1, 0, 1], [4, -4, -4]], dtype=float)
    positions = np.array([[0, 0, 0], c / 2])[None]
    box = np.stack((a, b, c))[None]
    src, dst, vectors = selected(positions, types[:, :2], box, np.sqrt(2), 5)
    np.testing.assert_array_equal(dst, np.repeat([0, 1], 5))
    np.testing.assert_array_equal(src, dst)
    np.testing.assert_array_equal(vectors, np.tile([-a, -b, b, a, b - a], (2, 1)))


@pytest.mark.parametrize("packed", [False, True])
def test_periodic_cell_gradient(packed: bool) -> None:
    torch = pytest.importorskip("torch")

    coord = torch.tensor([[0.1, 0.0, 0.0], [1.9, 0.0, 0.0]], dtype=torch.float64)
    box = torch.eye(3, dtype=coord.dtype)[None] * 2
    if packed:
        box = torch.cat([box, 1.5 * box])
    else:
        coord = coord[None]
    types = torch.zeros(coord.shape[:-1], dtype=torch.int64)
    strain = torch.zeros((), dtype=coord.dtype, requires_grad=True)
    scale = 1 + strain * coord.new_tensor([1.0, 0.0, 0.0])
    graph = build_neighbor_graph_ase(
        coord * scale,
        types,
        box * scale,
        0.5,
        n_node=torch.tensor([2, 0]) if packed else None,
    )
    loss = graph.edge_vec[graph.edge_mask].square().sum()
    loss.backward()
    assert loss.item() == pytest.approx(0.08)
    assert strain.grad.item() == pytest.approx(0.16)
