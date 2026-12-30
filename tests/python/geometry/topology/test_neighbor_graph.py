# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_edge_csr,
    canonicalize_neighbor_graph,
    node_ownership_mask,
    node_validity_mask,
    pad_and_guard_edges,
)


class TestBuildEdgeCSR(unittest.TestCase):
    def test_preserves_payload_and_builds_stable_permutations(self) -> None:
        edge_vec = np.arange(15, dtype=np.float64).reshape(5, 3)
        edge_mask = np.array([True, False, True, True, False])
        for index_dtype in (np.int32, np.int64):
            with self.subTest(index_dtype=index_dtype):
                edge_index = np.array(
                    [[2, 0, 1, 2, 0], [1, 2, 0, 0, 1]],
                    dtype=index_dtype,
                )
                (
                    result_index,
                    result_vec,
                    result_mask,
                    destination_order,
                    destination_row_ptr,
                    source_order,
                    source_row_ptr,
                ) = build_edge_csr(edge_index, edge_vec, edge_mask, n_nodes=3)

                np.testing.assert_array_equal(result_index, edge_index)
                np.testing.assert_array_equal(result_vec, edge_vec)
                np.testing.assert_array_equal(result_mask, edge_mask)
                np.testing.assert_array_equal(
                    destination_order, np.array([2, 3, 0, 1, 4])
                )
                np.testing.assert_array_equal(
                    destination_row_ptr, np.array([0, 2, 3, 3])
                )
                np.testing.assert_array_equal(source_order, np.array([2, 0, 3, 1, 4]))
                np.testing.assert_array_equal(source_row_ptr, np.array([0, 0, 1, 3]))
                self.assertEqual(destination_order.dtype, index_dtype)
                self.assertEqual(source_order.dtype, index_dtype)
                self.assertEqual(destination_row_ptr.dtype, np.int64)
                self.assertEqual(source_row_ptr.dtype, np.int64)

    def test_canonicalizes_destination_payload_stably(self) -> None:
        edge_index = np.array([[2, 0, 1, 2, 0], [1, 2, 0, 0, 1]], dtype=np.int64)
        edge_vec = np.arange(15, dtype=np.float64).reshape(5, 3)
        edge_mask = np.array([True, False, True, True, False])
        (
            result_index,
            result_vec,
            result_mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
        ) = build_edge_csr(
            edge_index,
            edge_vec,
            edge_mask,
            n_nodes=3,
            canonicalize=True,
        )

        expected_permutation = np.array([2, 3, 0, 1, 4])
        np.testing.assert_array_equal(result_index, edge_index[:, expected_permutation])
        np.testing.assert_array_equal(result_vec, edge_vec[expected_permutation])
        np.testing.assert_array_equal(
            result_mask, np.array([True, True, True, False, False])
        )
        np.testing.assert_array_equal(destination_order, np.arange(5))
        np.testing.assert_array_equal(destination_row_ptr, np.array([0, 2, 3, 3]))
        np.testing.assert_array_equal(source_order, np.arange(5))
        np.testing.assert_array_equal(source_row_ptr, np.array([0, 0, 1, 3]))

    def test_canonicalizes_neighbor_graph_at_deployment_boundary(self) -> None:
        edge_index = np.array([[2, 1, 0], [1, 0, 2]], dtype=np.int64)
        graph = NeighborGraph(
            n_node=np.array([3], dtype=np.int64),
            edge_index=edge_index,
            edge_vec=np.arange(9, dtype=np.float64).reshape(3, 3),
            edge_mask=np.array([True, True, True]),
        )

        result = canonicalize_neighbor_graph(graph, n_nodes=3)

        self.assertTrue(result.destination_sorted)
        np.testing.assert_array_equal(
            result.edge_index, edge_index[:, np.array([1, 0, 2])]
        )
        np.testing.assert_array_equal(result.destination_order, np.arange(3))

    def test_canonicalization_rebuilds_an_untrusted_canonical_claim(self) -> None:
        graph = NeighborGraph(
            n_node=np.array([2], dtype=np.int64),
            edge_index=np.array([[0, 1], [1, 0]], dtype=np.int64),
            edge_vec=np.zeros((2, 3), dtype=np.float64),
            edge_mask=np.array([True, True]),
            destination_order=np.array([1, 0], dtype=np.int64),
            destination_row_ptr=np.array([0, 1, 2], dtype=np.int64),
            source_order=np.array([0, 1], dtype=np.int64),
            source_row_ptr=np.array([0, 1, 2], dtype=np.int64),
            destination_sorted=True,
        )

        result = canonicalize_neighbor_graph(graph, n_nodes=2)

        np.testing.assert_array_equal(result.destination_order, np.arange(2))
        np.testing.assert_array_equal(
            result.edge_index,
            np.array([[1, 0], [0, 1]], dtype=np.int64),
        )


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
