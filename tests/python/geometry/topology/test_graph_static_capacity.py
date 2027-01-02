# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static capacity preserves the real-edge prefix and masks the unused slots."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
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


@pytest.mark.parametrize(
    ("nf", "width", "periodic"), [(1, 0, False), (0, 4, True), (0, 256, False)]
)
def test_empty_frame_has_no_addressable_guard_node(
    nf: int, width: int, periodic: bool
) -> None:
    coord = np.empty((nf, width, 3))
    types = np.empty((nf, width), dtype=np.int64)
    box = np.empty((nf, 3, 3)) if periodic else None
    for capacity in (None, 0):
        graph = build_neighbor_graph(
            coord,
            types,
            box,
            4.0,
            layout=GraphLayout(edge_capacity=capacity),
            with_csr=True,
        )
        assert graph.n_node.tolist() == [width] * nf
        assert graph.edge_index.shape == (2, 0)
        assert (
            graph.destination_row_ptr.tolist() == graph.source_row_ptr.tolist() == [0]
        )
    bounded = build_bounded_graph(coord, types, box, 4.0, 3, edge_dtype=coord.dtype)
    assert bounded.edge_index.shape == (2, 0)
    assert bounded.selection.centers.shape == (0, 3)
    _, _, rows, _ = DefaultNeighborList().build(coord, types, box, 4.0, [3])
    assert rows.shape == (nf, width, 3)
    with pytest.raises(ValueError, match="node"):
        build_neighbor_graph(
            coord, types, box, 4.0, layout=GraphLayout(edge_capacity=2)
        )


def test_self_images_at_capacity() -> None:
    """All six translations of the sole atom fit exactly at the inclusive cutoff."""
    xyz = torch.zeros((1, 1, 3), device=default_device(), dtype=torch.float64)
    types = torch.zeros((1, 1), device=default_device(), dtype=torch.long)
    unit = torch.eye(3, device=default_device(), dtype=xyz.dtype)
    inputs = xyz, types, unit[None], 1.0
    graph = build_neighbor_graph(*inputs, layout=GraphLayout(edge_capacity=6))
    assert graph.edge_mask.all() and graph.edge_index.count_nonzero() == 0
    assert sorted(graph.edge_vec.tolist()) == sorted(torch.cat((unit, -unit)).tolist())
    with pytest.raises(ValueError, match="edge overflow"):
        build_neighbor_graph(*inputs, layout=GraphLayout(edge_capacity=5))
