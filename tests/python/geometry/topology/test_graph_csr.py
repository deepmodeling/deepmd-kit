# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.geometry.csr import (
    build_edge_csr,
    canonicalize_neighbor_graph,
)
from deepmd.tensors.segments import (
    masked_endpoint_csr,
)
from tests.support.execution.edges import (
    validate_graph_csr_for_export,
)


def _canonical_inputs() -> dict[str, torch.Tensor]:
    edge_index = torch.tensor(
        [[1, 2, 0, 0], [0, 0, 1, 0]],
        dtype=torch.int64,
    )
    edge_vec = torch.zeros(4, 3, dtype=torch.float64)
    edge_mask = torch.tensor([True, True, True, False])
    (
        edge_index,
        _edge_vec,
        edge_mask,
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
    return {
        "edge_index": edge_index,
        "edge_mask": edge_mask,
        "destination_order": destination_order,
        "destination_row_ptr": destination_row_ptr,
        "source_order": source_order,
        "source_row_ptr": source_row_ptr,
    }


def test_csr_rows_exclude_padding() -> None:
    inputs = _canonical_inputs()
    validate_graph_csr_for_export(**inputs, node_count=3, destination_sorted=True)
    # A masked suffix names a valid endpoint, but neither CSR includes it.
    inputs["edge_index"][:, -1] = 2
    for name in ("destination_row_ptr", "source_row_ptr"):
        rows = inputs[name].clone()
        rows[-1] += 1
        with pytest.raises(ValueError, match="same slots"):
            validate_graph_csr_for_export(
                **{**inputs, name: rows}, node_count=3, destination_sorted=True
            )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_permutation_csr_keeps_dynamic_extents(dtype: torch.dtype) -> None:
    """One trace serves larger graphs, isolated nodes and empty edge lists."""

    def views(
        nodes: torch.Tensor, index: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        n = nodes.shape[0]
        vec = nodes.new_zeros((mask.shape[0], 3))
        dual = build_edge_csr(index, vec, mask, n)
        return (*dual[3:], *masked_endpoint_csr(index[1], mask, n))

    index = torch.tensor([[2, 0, 1, 2, 0], [2, 1, 0, 0, 1]], dtype=dtype)
    mask = torch.tensor([True, False, True, True, False])
    traced = make_fx(views, tracing_mode="symbolic")(torch.empty(35), index, mask)
    compiled = torch.compile(views, backend="eager", fullgraph=True)
    # Both endpoints have repeated keys and an active row beyond the trace extent.
    index[index == 2] = 511
    for count in (5, 0):
        edges, valid = index[:, :count], mask[:count]
        nodes = torch.empty(512)
        expected_views = traced(nodes, edges, valid)
        torch.testing.assert_close(compiled(nodes, edges, valid), expected_views)
        dst, dptr, src, sptr, order, ptr = expected_views
        validate_graph_csr_for_export(
            edges, valid, dst, dptr, src, sptr, node_count=512, destination_sorted=False
        )
        torch.testing.assert_close((order, ptr), (dst.long(), dptr))
        for endpoint, perm, offsets in ((edges[0], src, sptr), (edges[1], dst, dptr)):
            keys = endpoint.masked_fill(~valid, 512)
            expected = torch.argsort(keys, stable=True).to(dtype)
            torch.testing.assert_close(perm, expected)
            sizes = torch.bincount(endpoint[valid], minlength=512)
            torch.testing.assert_close(offsets.diff(), sizes)


def test_rejects_nonidentity_canonical_order() -> None:
    inputs = _canonical_inputs()
    inputs["destination_order"][:2] = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="identity destination_order"):
        validate_graph_csr_for_export(**inputs, node_count=3, destination_sorted=True)


def test_rejects_active_edge_outside_its_csr_row() -> None:
    inputs = _canonical_inputs()
    inputs["destination_row_ptr"][1] = 1
    with pytest.raises(ValueError, match="destination_order entries outside"):
        validate_graph_csr_for_export(**inputs, node_count=3, destination_sorted=True)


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
