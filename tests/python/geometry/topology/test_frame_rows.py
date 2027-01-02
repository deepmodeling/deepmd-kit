# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    compact_nodes,
    expand_node_values,
    frame_id_from_n_node,
    node_ownership_mask,
    node_validity_mask,
    pad_and_guard_edges,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    extend_graph_aparam,
)
from deepmd.dpmodel.neighbor.local.sites import (
    pack_molecules,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.tensors.device import (
    default_device,
)


def test_ragged_local_aparam_expands_to_halo_axis() -> None:
    n_node = torch.tensor([3, 4], dtype=torch.int64, device=default_device())
    n_local = torch.tensor([2, 1], dtype=torch.int64, device=default_device())
    aparam = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [99.0, 99.0]],
        ],
        dtype=torch.float64,
        device=default_device(),
    )
    with pytest.raises(ValueError, match="aparam capacity"):
        extend_graph_aparam(aparam[:, :1], n_node, n_local, 7)
    with pytest.raises(ValueError, match="aparam frame"):
        extend_graph_aparam(aparam[:1], n_node, n_local, 7)
    actual = extend_graph_aparam(aparam, n_node, n_local, 7)
    expected = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [0.0, 0.0],
            [5.0, 6.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=torch.float64,
        device=default_device(),
    )
    torch.testing.assert_close(actual, expected)


def test_zero_owned_aparam_expands_to_zeros() -> None:
    n_node = torch.tensor([3], dtype=torch.int64, device=default_device())
    n_local = torch.tensor([0], dtype=torch.int64, device=default_device())
    aparam = torch.empty(
        (1, 0, 2),
        dtype=torch.float64,
        device=default_device(),
    )
    actual = extend_graph_aparam(aparam, n_node, n_local, 3)
    torch.testing.assert_close(
        actual,
        torch.zeros((3, 2), dtype=torch.float64, device=default_device()),
    )


@pytest.mark.parametrize("size", [0, 2])
def test_compaction_keeps_empty_frame_offsets(size: int) -> None:
    counts = torch.tensor([0, size])
    graph = NeighborGraph(
        n_node=counts,
        edge_index=torch.tensor([[1, 0], [0, 1]])[:, :size],
        edge_vec=torch.zeros((size, 3)),
        edge_mask=torch.ones(size, dtype=torch.bool),
    )
    compacted, kept = compact_nodes(graph, torch.ones(size, dtype=torch.bool))
    torch.testing.assert_close(compacted.n_node, counts)
    torch.testing.assert_close(kept, torch.arange(size))
    torch.testing.assert_close(compacted.edge_index, graph.edge_index)
    torch.testing.assert_close(compacted.edge_vec, graph.edge_vec)
    torch.testing.assert_close(compacted.edge_mask, graph.edge_mask)


_RAGGED_IDS = [0] * 3 + [1] * 5 + [2] * 2


@pytest.mark.parametrize(
    ("counts", "total", "expected"),
    [
        ([3, 5, 2], None, _RAGGED_IDS),
        ([3, 5, 2], 10, _RAGGED_IDS),
        ([3, 5, 2], 12, [*_RAGGED_IDS, 2, 2]),
        ([4, 4], None, [0] * 4 + [1] * 4),
    ],
)
def test_frame_ids(counts: list[int], total: int | None, expected: list[int]) -> None:
    """Static padding belongs to the last frame."""
    actual = frame_id_from_n_node(np.array(counts), n_total=total)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_frame_offsets_exceed_the_count_dtype(dtype: type) -> None:
    """A per-frame count need not represent the entire padded node axis."""
    counts = np.full(3, 100, dtype=dtype)
    types = np.zeros(300, dtype=np.int64)
    graph, _, _ = pack_molecules(
        np.zeros((300, 3)), types, None, counts, min_frame_size=1
    )
    np.testing.assert_array_equal(
        frame_id_from_n_node(graph.n_node), np.repeat(np.arange(3), 100)
    )
    index = np.arange(302)
    valid = index < 300
    np.testing.assert_array_equal(
        frame_id_from_n_node(counts, 302), np.minimum(index // 100, 2)
    )
    np.testing.assert_array_equal(node_validity_mask(counts, 302), valid)
    np.testing.assert_array_equal(
        node_ownership_mask(counts, counts - 2, 302), valid & (index % 100 < 98)
    )


def test_molecular_counts_match_the_packed_atom_axis() -> None:
    coord = np.zeros((3, 3))
    types = np.zeros(3, dtype=np.int64)
    counts = np.array([1, 2])
    graph, _, _ = pack_molecules(coord, types, None, counts, min_frame_size=1)
    np.testing.assert_array_equal(graph.token_mask[:, 1:-1].sum(1), counts)
    for invalid in (np.array([2, 2]), np.array([3, -1, 1])):
        with pytest.raises(ValueError, match="molecular"):
            pack_molecules(coord, types, None, invalid, min_frame_size=1)
    types[-1] = -1
    with pytest.raises(ValueError, match="real atoms"):
        pack_molecules(coord, types, None, counts, min_frame_size=1)


def test_compact_nodes_recounts_frames_and_renumbers_edges() -> None:
    """A padded graph compacts onto its real nodes, frame blocks intact.

    Two frames padded to a width of four: frame 0 holds three real atoms and
    frame 1 holds two, so the flat axis carries phantoms at 3, 6 and 7.
    """
    node_mask = np.array([1, 1, 1, 0, 1, 1, 0, 0], dtype=bool)
    graph = NeighborGraph(
        n_node=np.array([4, 4], dtype=np.int64),
        edge_index=np.array([[0, 1, 4], [1, 2, 5]], dtype=np.int64),
        edge_vec=np.arange(9, dtype=np.float64).reshape(3, 3),
        edge_mask=np.ones(3, dtype=bool),
    )
    graph = attach_edge_csr(graph, len(node_mask), destination_sorted=True)
    compacted, keep_index = compact_nodes(graph, node_mask)

    np.testing.assert_array_equal(compacted.n_node, [3, 2])
    np.testing.assert_array_equal(keep_index, [0, 1, 2, 4, 5])
    # Frame 1's nodes 4 and 5 sit at 3 and 4 once frame 0's phantom is gone.
    np.testing.assert_array_equal(compacted.edge_index, [[0, 1, 3], [1, 2, 4]])
    np.testing.assert_array_equal(
        frame_id_from_n_node(compacted.n_node), [0, 0, 0, 1, 1]
    )
    # The edge payload is untouched: no edge is dropped, only renumbered.
    np.testing.assert_array_equal(compacted.edge_vec, graph.edge_vec)
    np.testing.assert_array_equal(compacted.edge_mask, graph.edge_mask)

    assert compacted.destination_sorted
    np.testing.assert_array_equal(compacted.destination_row_ptr, [0, 0, 1, 2, 2, 3])
    np.testing.assert_array_equal(compacted.source_row_ptr, [0, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(compacted.destination_order, graph.destination_order)
    np.testing.assert_array_equal(compacted.source_order, graph.source_order)

    # Gathering onto the compact axis and expanding back is the identity on
    # the real nodes and zero on the phantoms.
    values = np.arange(8, dtype=np.float64)[:, None]
    restored = expand_node_values(values[keep_index], keep_index, 8)
    np.testing.assert_array_equal(
        restored.ravel(), [0.0, 1.0, 2.0, 0.0, 4.0, 5.0, 0.0, 0.0]
    )


def test_compact_nodes_refuses_to_drop_a_node_that_carries_an_edge() -> None:
    """Renumbering a node with an edge would silently redirect that edge."""
    graph = NeighborGraph(
        n_node=np.array([3], dtype=np.int64),
        edge_index=np.array([[0], [1]], dtype=np.int64),
        edge_vec=np.zeros((1, 3), dtype=np.float64),
        edge_mask=np.ones(1, dtype=bool),
    )
    with pytest.raises(ValueError, match="still carries an edge"):
        compact_nodes(graph, np.array([1, 0, 1], dtype=bool))


class TestNodeValidityMask(unittest.TestCase):
    def test_no_padding_all_true(self) -> None:
        n_node = np.array([2, 3], dtype=np.int64)  # sum = 5
        mask = node_validity_mask(n_node, 5)
        np.testing.assert_array_equal(mask, np.array([True] * 5))

    def test_with_padding_prefix(self) -> None:
        n_node = np.array([2, 3], dtype=np.int64)  # 5 real
        mask = node_validity_mask(n_node, 8)  # N_max = 8 => 3 padding
        np.testing.assert_array_equal(mask, np.array([True] * 5 + [False] * 3))


@pytest.mark.parametrize(
    ("nodes", "local", "expected"),
    [
        ([5], [3], [1, 1, 1, 0, 0]),
        ([3, 4], [2, 1], [1, 1, 0, 1, 0, 0, 0]),
        ([4, 3], [4, 3], [1] * 7),
        ([2, 3], [0, 2], [0, 0, 1, 1, 0]),
    ],
)
def test_node_ownership(
    nodes: list[int], local: list[int], expected: list[int]
) -> None:
    mask = node_ownership_mask(np.array(nodes), np.array(local), sum(nodes))
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(("capacity", "size"), [(None, 5), (6, 6)])
def test_edge_guards(capacity: int | None, size: int) -> None:
    index = np.array([[1, 0, 2], [0, 1, 0]], dtype=np.int64)
    vec = np.arange(9, dtype=np.float64).reshape(3, 3)
    edges, vectors, mask = pad_and_guard_edges(index, vec, capacity, min_edges=2)
    np.testing.assert_array_equal(mask, np.arange(size) < 3)
    np.testing.assert_array_equal(edges[:, :3], index)
    np.testing.assert_array_equal(vectors[:3], vec)
    np.testing.assert_array_equal(vectors[3:], 0.0)
    np.testing.assert_array_equal(edges[:, 3:], 0)
