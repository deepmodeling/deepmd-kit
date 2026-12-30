# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for PyTorch graph-lower CSR construction and export validation."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.neighbor.graph import (
    build_edge_csr,
)
from deepmd.dpmodel.neighbor.graph.csr import (
    masked_endpoint_csr,
)
from deepmd.execution.neighbor.csr import (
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
    # Both endpoints have repeated keys and an active row beyond the trace extent.
    index[index == 2] = 511
    for count in (5, 0):
        edges, valid = index[:, :count], mask[:count]
        dst, dptr, src, sptr, order, ptr = traced(torch.empty(512), edges, valid)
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
