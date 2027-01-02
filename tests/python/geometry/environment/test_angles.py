# SPDX-License-Identifier: LGPL-3.0-or-later
from itertools import (
    combinations,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa3.repflow import (
    graph_angle_cos,
)
from deepmd.dpmodel.neighbor.local.edge_pairs import (
    center_edge_pairs,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_center_edge_pairs(backend: str) -> None:
    """Compact pairs fill every column. Static pairs retain the full row width."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    cases = [
        (np.array([], dtype=np.int64), np.array([], dtype=bool), 3, None),
        (rng.integers(0, 5, size=23), rng.random(23) > 0.3, 5, None),
        (np.repeat([0, 1], 3), np.array([1, 0, 1, 1, 1, 1], dtype=bool), 2, 3),
    ]
    flags = ((True, True), (False, True), (True, False), (False, False))
    for centers, active, nodes, width in cases:
        for ordered, include_self in flags:
            options = (
                {}
                if ordered and include_self
                else {
                    "ordered": ordered,
                    "include_self": include_self,
                }
            )
            query, key, valid = center_edge_pairs(
                xp.asarray(centers),
                xp.asarray(active),
                nodes,
                static_nnei=width,
                **options,
            )
            expected = [
                (i, j)
                for i in np.flatnonzero(active)
                for j in np.flatnonzero(active)
                if centers[i] == centers[j]
                and (ordered or i <= j)
                and (include_self or i != j)
            ]
            size = len(expected) if width is None else nodes * width**2
            assert query.shape == key.shape == valid.shape == (size,)
            if width is None:
                assert valid.all()
            pairs = zip(query[valid].tolist(), key[valid].tolist(), strict=True)
            assert sorted(pairs) == expected


def test_graph_angle_cos_without_edge_slots() -> None:
    """Even masked angles need valid edge indices for the cosine gather."""
    graph = build_neighbor_graph(
        np.zeros((1, 1, 3)),
        np.zeros((1, 1), dtype=np.int64),
        None,
        1.0,
        layout=GraphLayout(min_edges=0),
    )
    q, k, _ = center_edge_pairs(graph.edge_index[1], graph.edge_mask, 1)
    assert graph_angle_cos((q, k), graph.edge_vec).shape == (0,)


_EPS = 1e-6


@pytest.mark.parametrize(
    ("neighbor", "expected"),
    [([0, 1, 0], 0.0), ([-1, 0, 0], -(1 - _EPS) / (1 + _EPS) ** 2)],
)
def test_unit_vectors(neighbor: list[int], expected: float) -> None:
    """Only the origin has two neighbors within the cutoff."""
    coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], neighbor]])
    graph = build_neighbor_graph(coord, np.array([[0, 0, 0]]), None, 1.1)
    q, k, _ = center_edge_pairs(
        graph.edge_index[1], graph.edge_mask, 3, include_self=False, ordered=False
    )
    cosine = graph_angle_cos((q, k), graph.edge_vec)
    np.testing.assert_allclose(cosine, [expected], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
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
    points: np.ndarray, rcut: float, a_rcut: float, atol: float, backend: str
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

    xp = np if backend == "numpy" else pytest.importorskip("torch")
    types = xp.zeros((1, len(points)), dtype=xp.int32)
    graph = build_neighbor_graph(xp.asarray(points[None]), types, None, rcut)
    active = graph.edge_mask & (xp.linalg.vector_norm(graph.edge_vec, axis=-1) < a_rcut)
    q, k, _ = center_edge_pairs(
        graph.edge_index[1], active, len(points), include_self=False, ordered=False
    )
    cosines = graph_angle_cos((q, k), graph.edge_vec)
    for slot, edges in enumerate(np.stack([q, k], axis=1)):
        center, other = np.asarray(graph.edge_index)[1, edges]
        assert center == other
        a, b = sorted(np.asarray(graph.edge_index)[0, edges])
        key = center, a, b
        assert key in expected
        np.testing.assert_allclose(
            cosines[slot], expected.pop(key), rtol=1e-12, atol=atol
        )
    assert not expected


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
