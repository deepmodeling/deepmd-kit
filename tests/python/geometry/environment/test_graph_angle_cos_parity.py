# SPDX-License-Identifier: LGPL-3.0-or-later
"""Angle coverage, regularized cosines and derivatives of zero-length edges."""

from itertools import (
    combinations,
)

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    attach_angles,
    build_neighbor_graph,
    graph_angle_cos,
)


def test_graph_angle_cos_without_edge_slots() -> None:
    """Even masked angles need valid edge indices for the cosine gather."""
    graph = build_neighbor_graph(
        np.zeros((1, 1, 3)),
        np.zeros((1, 1), dtype=np.int64),
        None,
        1.0,
        layout=GraphLayout(min_edges=0),
    )
    result = attach_angles(graph, a_rcut=1.0)
    assert result.angle_index.shape == (2, 0)
    assert result.angle_mask.shape == (0,)
    assert graph_angle_cos(result.angle_index, result.edge_vec).shape == (0,)
    with pytest.raises(ValueError, match="requires at least one edge slot"):
        attach_angles(graph, a_rcut=1.0, layout=GraphLayout(angle_capacity=2))


_EPS = 1e-6


@pytest.mark.parametrize(
    ("neighbor", "expected"),
    [([0, 1, 0], 0.0), ([-1, 0, 0], -(1 - _EPS) / (1 + _EPS) ** 2)],
)
def test_unit_vectors(neighbor: list[int], expected: float) -> None:
    """Only the origin has two neighbors within the cutoff."""
    coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], neighbor]])
    graph = build_neighbor_graph(coord, np.array([[0, 0, 0]]), None, 1.1)
    graph = attach_angles(graph, a_rcut=1.1)
    cosine = graph_angle_cos(graph.angle_index, graph.edge_vec)
    assert graph.angle_mask.sum() == 1
    np.testing.assert_allclose(
        cosine[graph.angle_mask], [expected], rtol=1e-6, atol=0 if expected else 1e-6
    )


@pytest.mark.parametrize(
    ("points", "rcut", "a_rcut", "atol"),
    [
        (np.random.default_rng(42).uniform(-1, 1, (4, 3)), 3.0, 2.5, 1e-12),
        (
            np.vstack(
                [np.zeros(3), np.random.default_rng(7).uniform(0.1, 0.4, (2, 3))]
            ),
            2.0,
            2.0,
            0.0,
        ),
    ],
)
def test_all_angles_from_coordinates(
    points: np.ndarray, rcut: float, a_rcut: float, atol: float
) -> None:
    expected = {}
    for center, point in enumerate(points):
        vectors = points - point
        distance = np.linalg.norm(vectors, axis=1)
        neighbors = np.flatnonzero((distance > 0) & (distance < a_rcut))
        for a, b in combinations(neighbors, 2):
            denominator = (distance[a] + _EPS) * (distance[b] + _EPS)
            expected[center, a, b] = (
                (1 - _EPS) * (vectors[a] @ vectors[b]) / denominator
            )
    assert expected

    types = np.zeros((1, len(points)), dtype=np.int32)
    graph = attach_angles(build_neighbor_graph(points[None], types, None, rcut), a_rcut)
    cosines = graph_angle_cos(graph.angle_index, graph.edge_vec)
    for slot in np.flatnonzero(graph.angle_mask):
        edges = graph.angle_index[:, slot]
        center, other = graph.edge_index[1, edges]
        assert center == other
        a, b = sorted(graph.edge_index[0, edges])
        key = center, a, b
        assert key in expected
        np.testing.assert_allclose(
            cosines[slot], expected.pop(key), rtol=1e-12, atol=atol
        )
    assert not expected


def test_graph_angle_cos_torch_matches_numpy() -> None:
    """graph_angle_cos on torch tensors matches numpy output (array-API compat)."""
    torch = pytest.importorskip("torch")

    coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], [0.0, 1.0, 0], [1.0, 1.0, 0]]])
    atype = np.array([[0, 0, 0, 0]])
    ng = attach_angles(build_neighbor_graph(coord, atype, None, 3.0), a_rcut=3.0)
    angle_index_np = np.asarray(ng.angle_index)
    edge_vec_np = np.asarray(ng.edge_vec)

    cos_np = np.asarray(graph_angle_cos(angle_index_np, edge_vec_np))

    angle_index_t = torch.from_numpy(angle_index_np)
    edge_vec_t = torch.from_numpy(edge_vec_np)
    cos_t = graph_angle_cos(angle_index_t, edge_vec_t)
    cos_t_np = cos_t.numpy()

    np.testing.assert_allclose(cos_t_np, cos_np, rtol=1e-14, atol=1e-14)


def test_graph_angle_cos_zero_edge_grad_is_finite() -> None:
    """First and second derivatives stay finite at a zero-length edge."""
    torch = pytest.importorskip("torch")

    eps = 1e-6
    angle_index = torch.tensor([[0], [1]])
    edge_vec = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    cosine = graph_angle_cos(angle_index, edge_vec, eps=eps)
    (gradient,) = torch.autograd.grad(cosine.sum(), edge_vec, create_graph=True)
    # Only the numerator contributes at a zero dot product.
    expected = torch.zeros_like(edge_vec)
    expected[0, 0] = (1.0 - eps) / (eps * (1.0 + eps))
    torch.testing.assert_close(gradient, expected)

    # At zero the ordinary norm has a finite first derivative in Torch,
    # but differentiating it again yields NaNs.
    (second,) = torch.autograd.grad(gradient[0, 0], edge_vec)
    assert torch.isfinite(second).all()
    assert second[1, 0].item() == pytest.approx((1.0 - eps) / (1.0 + eps) ** 2)
