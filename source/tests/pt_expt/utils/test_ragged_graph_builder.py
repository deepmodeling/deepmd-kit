# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed neighbor graph construction across search backends."""

from unittest import (
    mock,
)

import pytest
import torch

from deepmd.pt.utils.nv_nlist import (
    is_nv_available,
)
from deepmd.pt_expt.utils import (
    graph_builder,
)
from deepmd.pt_expt.utils.graph_builder import (
    build_ragged_neighbor_graph,
)
from deepmd.pt_expt.utils.vesin_neighbor_list import (
    is_vesin_torch_available,
)
from deepmd.pt_expt.utils.vesin_search import (
    VesinNeighborSearch,
)

from ...common.dpmodel.test_neighbor_graph import (
    assert_csr_consistent,
)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("method", ["dense", "ase", "vesin", "nv"])
def test_packed_frames(periodic: bool, device: str, method: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if method == "nv" and not is_nv_available():
        pytest.skip("NV requires nvalchemiops")
    if method == "vesin" and not is_vesin_torch_available():
        pytest.skip("Vesin unavailable")
    if method == "ase":
        pytest.importorskip("ase")
    coord = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.0, 0.0] if periodic else [0.0, 0.0, 0.0],
            [6.8, 0.0, 0.0] if periodic else [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    box = None
    if periodic:
        box = torch.diag_embed(
            coord.new_tensor([5.0, 6.0, 7.0])[:, None].expand(-1, 3)
        ).requires_grad_()
    from deepmd.dpmodel.utils.neighbor_graph import (
        csr,
    )

    with (
        mock.patch.object(
            graph_builder, "_pad_frames", wraps=graph_builder._pad_frames
        ) as pad,
        mock.patch.object(
            VesinNeighborSearch,
            "compute",
            autospec=True,
            side_effect=VesinNeighborSearch.compute,
        ) as compute,
        mock.patch.object(csr, "build_edge_csr", wraps=csr.build_edge_csr) as build,
    ):
        graph = build_ragged_neighbor_graph(
            method,
            coord,
            torch.tensor([0, 1, 0, 1, -1], device=device),
            torch.tensor([2, 0, 3], device=device),
            box,
            1.5,
            None,
            with_csr=True,
        )
    build.assert_called_once()
    if method == "vesin":
        assert [call.args[1].shape[0] for call in compute.call_args_list] == [2, 3]
    if method != "dense":
        pad.assert_not_called()
    assert graph.n_node.tolist() == [2, 0, 2]
    assert sorted(graph.edge_index[:, graph.edge_mask].T.tolist()) == [
        [0, 1],
        [1, 0],
        [2, 3],
        [3, 2],
    ]
    assert_csr_consistent(graph)
    assert graph.destination_row_ptr.tolist() == [0, 1, 2, 3, 4]
    assert graph.source_row_ptr.tolist() == [0, 1, 2, 3, 4]
    last = [-0.4, 0.0, 0.0] if periodic else [0.0, 1.0, 0.0]
    vectors = coord.new_tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], last, [-x for x in last]]
    )
    centers = graph.edge_index[1, graph.edge_mask]
    torch.testing.assert_close(graph.edge_vec[graph.edge_mask], vectors[centers])
    graph.edge_vec.square().sum().backward()
    torch.testing.assert_close(coord.grad[:4], -4 * vectors)
    torch.testing.assert_close(coord.grad[4], coord.new_zeros(3))
    if periodic:
        expected = torch.zeros_like(box)
        expected[2, 0, 0] = 1.6
        torch.testing.assert_close(box.grad, expected)


@pytest.mark.parametrize("method", ["dense", "cell"])
def test_rectangular_dispatch_rejects_counts(method):
    with pytest.raises(ValueError, match="rectangular"):
        graph_builder.build_neighbor_graph_for_method(
            method,
            torch.zeros((2, 3)),
            torch.zeros(2, dtype=torch.long),
            None,
            1.0,
            None,
            n_node=torch.tensor([2]),
        )


def test_nv_packed_numpy_types():
    import numpy as np

    from deepmd.pt_expt.utils.nv_graph_builder import (
        build_neighbor_graph_nv,
    )

    if not is_nv_available():
        pytest.skip("NV requires nvalchemiops")
    graph = build_neighbor_graph_nv(
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64),
        np.array([0, 1]),
        None,
        1.5,
        n_node=torch.tensor([2]),
    )
    assert graph.edge_mask.sum() == 2
