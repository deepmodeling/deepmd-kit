# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static capacity preserves the real-edge prefix and masks the unused slots."""

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    build_neighbor_graph,
)


@pytest.fixture
def small_system() -> tuple[np.ndarray, ...]:
    coord = np.random.default_rng(0).normal(size=(1, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    return coord, atype, box


def test_static_edge_capacity(small_system: tuple[np.ndarray, ...]) -> None:
    dynamic = build_neighbor_graph(*small_system, 4.0)
    static = build_neighbor_graph(
        *small_system, 4.0, layout=GraphLayout(edge_capacity=64)
    )
    assert static.edge_index.shape == (2, 64)
    assert static.edge_vec.shape == (64, 3)
    count = int(dynamic.edge_mask.sum())
    assert 1 < count < 64
    np.testing.assert_array_equal(static.edge_mask, np.arange(64) < count)
    np.testing.assert_array_equal(static.edge_vec[count:], 0.0)
    np.testing.assert_array_equal(
        static.edge_index[:, :count], dynamic.edge_index[:, dynamic.edge_mask]
    )
    np.testing.assert_array_equal(
        static.edge_vec[:count], dynamic.edge_vec[dynamic.edge_mask]
    )


def test_overflow_raises(small_system: tuple[np.ndarray, ...]) -> None:
    with pytest.raises(ValueError, match="edge overflow"):
        build_neighbor_graph(*small_system, 4.0, layout=GraphLayout(edge_capacity=1))


def test_empty_frame_has_no_addressable_guard_node() -> None:
    coord = np.empty((1, 0, 3))
    types = np.empty((1, 0), dtype=np.int64)
    for capacity in (None, 0):
        graph = build_neighbor_graph(
            coord, types, None, 4.0, layout=GraphLayout(edge_capacity=capacity)
        )
        assert graph.edge_index.shape == (2, 0)
    with pytest.raises(ValueError, match="node"):
        build_neighbor_graph(
            coord, types, None, 4.0, layout=GraphLayout(edge_capacity=2)
        )
