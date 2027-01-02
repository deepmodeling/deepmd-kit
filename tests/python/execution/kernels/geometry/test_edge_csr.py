# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    EdgeCache,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from tests.support.pytest.targets import (
    DEVICES,
)


@pytest.mark.parametrize("device", DEVICES)
def test_csr_sorts_each_endpoint_stably(device: str) -> None:
    import torch

    from deepmd.execution.kernels.dpa4.topology import (
        cached_edge_csr,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    n_node = 1000
    generator = torch.Generator(device=device).manual_seed(7)
    src, dst = torch.randint(0, n_node, (2, 50_000), generator=generator, device=device)
    cache = _edge_cache(src, dst)
    for direction, key in (("src", src), ("dst", dst)):
        order, row_ptr = cached_edge_csr(cache, direction, n_node)
        assert order.dtype == torch.int64 and row_ptr.dtype == torch.int64
        torch.testing.assert_close(
            order, torch.argsort(key, stable=True), rtol=0, atol=0
        )
        counts = torch.bincount(key, minlength=n_node)
        assert row_ptr[0] == 0
        torch.testing.assert_close(row_ptr[1:], torch.cumsum(counts, 0), rtol=0, atol=0)


def _edge_cache(src: Any, dst: Any) -> EdgeCache:
    fields = dict.fromkeys(
        ("edge_type_feat", "edge_vec", "edge_len", "edge_rbf", "edge_env", "deg")
    )
    return EdgeCache(src=src, dst=dst, inv_sqrt_deg=None, **fields)


def test_large_node_counts_keep_int64_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from deepmd.execution.kernels.dpa4 import (
        topology,
    )

    sorted_dtypes = []
    argsort = torch.argsort

    def recording_argsort(key: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        sorted_dtypes.append(key.dtype)
        return argsort(key, *args, **kwargs)

    monkeypatch.setattr(torch, "argsort", recording_argsort)
    key = torch.tensor([5, 1, 3, 1, 0, 5])
    expected = argsort(key, dim=0, stable=True)
    for bound in (6, 5):
        monkeypatch.setattr(topology, "_INT32_MAX", bound)
        cache = _edge_cache(key, key.flip(0))
        order, _ = topology.cached_edge_csr(cache, "src", 6)
        torch.testing.assert_close(order, expected, rtol=0, atol=0)
    assert sorted_dtypes == [torch.int32, torch.int64]


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
def test_edge_csr_preserves_symbolic_node_count() -> None:
    """Keep the CSR row-pointer length tied to the dynamic node axis."""

    class EdgeCSR(torch.nn.Module):
        def forward(
            self,
            key: torch.Tensor,
            nodes: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return edge_csr(key, nodes.shape[0])

    key = torch.tensor([0, 2, 1, 6, 2, 0, 5, 3, 6, 4, 1])
    nodes = torch.empty(7)
    exported = torch.export.export(
        EdgeCSR(),
        (key, nodes),
        dynamic_shapes=(
            {0: torch.export.Dim("n_edge", min=2)},
            {0: torch.export.Dim("n_node", min=2)},
        ),
        strict=False,
    )

    assert all(
        "bincount" not in str(node.target) for node in exported.graph_module.graph.nodes
    )
    replay_key = torch.tensor([4, 0, 1, 4, 3, 1, 0, 2])
    replay_nodes = torch.empty(5)
    order, row_ptr = exported.module()(replay_key, replay_nodes)
    torch.testing.assert_close(order, torch.tensor([1, 6, 2, 5, 7, 4, 0, 3]))
    torch.testing.assert_close(row_ptr, torch.tensor([0, 2, 4, 5, 6, 8]))
