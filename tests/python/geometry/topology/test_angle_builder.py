# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    angle_padding_fraction,
    angle_to_edge_sum,
    angle_to_node_sum,
    attach_angles,
    build_angle_index,
    build_neighbor_graph,
    pad_and_guard_angles,
)


@pytest.mark.parametrize(("capacity", "size"), [(None, 4), (5, 5)])
def test_angle_guards(capacity: int | None, size: int) -> None:
    pairs = np.array([[0, 1], [1, 0]])
    index, mask = pad_and_guard_angles(pairs, angle_capacity=capacity, min_angles=2)
    assert index.shape == (2, size)
    np.testing.assert_array_equal(mask, np.arange(size) < 2)
    np.testing.assert_array_equal(index[:, mask], pairs)


def test_pad_angles_overflow_raises() -> None:
    with pytest.raises(ValueError, match="angle overflow"):
        pad_and_guard_angles(np.zeros((2, 6), dtype=np.int64), angle_capacity=4)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_angle_selection(backend: str) -> None:
    """The masked edge and the edge at the cutoff cannot form angles."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    edges = xp.asarray([[1, 0, 2, 2, 3, 3], [0, 1, 0, 1, 0, 1]])
    vectors = xp.asarray([[d, 0, 0] for d in (0.5, 0.4, 1.0, 0.6, 0.7, 0.3)])
    mask = xp.asarray([True] * 5 + [False])
    index, valid = build_angle_index(edges, vectors, mask, 4, a_rcut=1.0)
    assert sorted(index[:, valid].T.tolist()) == [[0, 4], [1, 3]]
    index, valid = build_angle_index(
        edges,
        vectors,
        mask,
        4,
        a_rcut=1.0,
        ordered=True,
        layout=GraphLayout(angle_capacity=10),
    )
    assert index.shape == (2, 10)
    assert valid.shape == (10,)
    assert sorted(index[:, valid].T.tolist()) == [[0, 4], [1, 3], [3, 1], [4, 0]]


def test_attach_angles_preserves_edges_and_respects_cutoff() -> None:
    """Only the first center has two neighbors inside the angular cutoff."""
    coord = np.array([[[0.0, 0, 0], [0.8, 0, 0], [0, 0.8, 0]]])
    graph = build_neighbor_graph(coord, np.array([[0, 0, 0]]), None, 2.0)
    assert graph.angle_index is None and graph.angle_mask is None
    result = attach_angles(graph, a_rcut=1.0)
    np.testing.assert_array_equal(result.n_node, graph.n_node)
    np.testing.assert_array_equal(result.edge_index, graph.edge_index)
    np.testing.assert_array_equal(result.edge_mask, graph.edge_mask)
    np.testing.assert_array_equal(result.edge_vec, graph.edge_vec)
    assert result.angle_index.shape == (2, result.angle_mask.size)
    assert result.angle_mask.sum() == 1
    pairs = result.angle_index[:, result.angle_mask]
    assert result.edge_mask[pairs].all()
    assert (np.linalg.norm(result.edge_vec[pairs], axis=-1) < 1.0).all()
    assert (result.edge_index[1, pairs] == 0).all()


def test_triangle_angle_pairs() -> None:
    """Each center contributes one unordered pair or four ordered pairs with self."""
    coord = np.array([[[0.0, 0, 0], [0.6, 0, 0], [0, 0.6, 0]]])
    graph = build_neighbor_graph(coord, np.array([[0, 0, 0]]), None, 2.0)
    for full, capacity in ((False, None), (True, 10)):
        result = attach_angles(
            graph,
            a_rcut=1.5,
            ordered=full,
            include_self=full,
            layout=GraphLayout(angle_capacity=20, node_capacity=capacity),
        )
        assert result.angle_index.shape == (2, 20)
        assert result.angle_mask.shape == (20,)
        expected = []
        for center in range(3):
            a, b = np.flatnonzero(graph.edge_mask & (graph.edge_index[1] == center))
            expected.append([a, b])
            if full:
                expected.extend([[a, a], [b, a], [b, b]])
        assert sorted(result.angle_index[:, result.angle_mask].T.tolist()) == sorted(
            expected
        )


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("padded", [False, True])
def test_angle_aggregation(backend: str, padded: bool) -> None:
    """Callers zero unused angle weights before summing by query edge and center."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    edges = xp.asarray([[1, 2, 0, 2], [0, 0, 1, 1]])
    pairs = xp.asarray([[0, 0, 1, 2, 3], [0, 1, 0, 3, 2]])
    weights = xp.asarray([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    if padded:
        pairs, mask = pad_and_guard_angles(pairs, angle_capacity=7)
        data = weights * mask
    else:
        data = weights[:5]
    np.testing.assert_array_equal(angle_to_edge_sum(data, pairs, 4), [3, 4, 8, 16])
    np.testing.assert_array_equal(angle_to_node_sum(data, pairs, edges, 3), [7, 24, 0])


def test_angle_padding_fraction() -> None:
    """Only the middle atom forms an angle at the 1.5 Å cutoff."""
    coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]])
    graph = build_neighbor_graph(
        coord, np.array([[0, 1, 0]]), np.eye(3)[None] * 10, 3.0
    )
    assert angle_padding_fraction(graph) == 0.0
    padded = attach_angles(graph, 1.5, layout=GraphLayout(angle_capacity=20))
    assert angle_padding_fraction(padded) == pytest.approx(0.95)
    empty = attach_angles(graph, 0.01, layout=GraphLayout(angle_capacity=0))
    assert empty.angle_mask.shape == (0,)
    assert angle_padding_fraction(empty) == 0.0
