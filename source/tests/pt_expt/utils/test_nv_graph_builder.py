# SPDX-License-Identifier: LGPL-3.0-or-later
"""nvalchemiops carry-all NeighborGraph builder: neighbor SET must equal the
in-tree ``dense`` carry-all reference. CUDA + nvalchemi-toolkit-ops only.
"""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.utils.exclude_mask import (
    PairExcludeMask,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    build_neighbor_graph,
)

from ...common.dpmodel.test_neighbor_graph import (
    assert_csr_consistent,
)

nv_builder = pytest.importorskip("deepmd.pt_expt.utils.nv_graph_builder")
from deepmd.pt.utils.nv_nlist import (
    is_nv_available,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_nv_available()),
    reason="nvalchemiops requires CUDA + nvalchemi-toolkit-ops",
)


def _edge_multiset(ng):
    edge_index = np.asarray(ng.edge_index.cpu())
    edge_vec = np.asarray(ng.edge_vec.detach().cpu())
    edge_mask = np.asarray(ng.edge_mask.cpu())
    return sorted(
        (
            int(edge_index[0, edge]),
            int(edge_index[1, edge]),
            tuple(np.round(edge_vec[edge], 10)),
        )
        for edge in range(edge_index.shape[1])
        if edge_mask[edge]
    )


@pytest.mark.parametrize("periodic", [False, True])  # non-PBC and PBC
def test_nv_matches_intree_carry_all(periodic):
    dev = torch.device("cuda")
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.1, 0.0], [1.8, 1.8, 0.0]]],
        dtype=torch.float64,
        device=dev,
    )
    box = (
        (torch.eye(3, dtype=torch.float64, device=dev) * 3.0).reshape(1, 3, 3)
        if periodic
        else None
    )
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=dev)
    ng_ref = build_neighbor_graph(coord, atype, box, 2.0)
    ng = nv_builder.build_neighbor_graph_nv(coord, atype, box, 2.0)
    assert _edge_multiset(ng) == _edge_multiset(ng_ref)


def test_nv_batches_frames_without_python_loop():
    """NV batches flattened training coordinates without a per-frame loop."""
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    coord = torch.tensor(
        rng.random((3, 5, 3)) * 3.0, dtype=torch.float64, device=dev
    ).reshape(3, -1)
    box = (
        (torch.eye(3, dtype=torch.float64, device=dev) * 4.0)
        .reshape(1, 3, 3)
        .repeat(3, 1, 1)
    )
    atype = torch.tensor(
        [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 0, 1, 1, 0]],
        dtype=torch.int64,
        device=dev,
    )
    ng_ref = build_neighbor_graph(coord, atype, box, 2.0)
    ng = nv_builder.build_neighbor_graph_nv(coord, atype, box, 2.0)
    assert _edge_multiset(ng) == _edge_multiset(ng_ref)


def test_nv_edge_vec_is_differentiable():
    dev = torch.device("cuda")
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.1, 0.0], [1.8, 1.8, 0.0]]],
        dtype=torch.float64,
        device=dev,
    ).requires_grad_(True)
    box = (torch.eye(3, dtype=torch.float64, device=dev) * 3.0).reshape(1, 3, 3)
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=dev)
    ng = nv_builder.build_neighbor_graph_nv(coord, atype, box, 2.0)
    (ng.edge_vec**2).sum().backward()
    assert coord.grad is not None and torch.any(coord.grad != 0)


@pytest.mark.parametrize("compact", [False, True])
def test_nv_all_virtual_exclusion(compact: bool) -> None:
    graph = nv_builder.build_neighbor_graph_nv(
        torch.zeros((1, 3), device="cuda", dtype=torch.float64),
        torch.tensor([-1], device="cuda"),
        None,
        2.0,
        n_node=torch.tensor([1], device="cuda"),
        pair_excl=PairExcludeMask(1, [(0, 0)]),
        compact=compact,
        canonicalize=True,
    )
    assert graph.edge_mask.numel() == (0 if compact else 2)
    assert not graph.edge_mask.any()
    assert_csr_consistent(graph)


def test_nv_excludes_virtual_atoms_like_dense():
    """Virtual atoms (atype < 0) excluded as center AND neighbor (dense contract)."""
    dev = torch.device("cuda")
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.1, 0.0], [1.8, 1.8, 0.0]]],
        dtype=torch.float64,
        device=dev,
    )
    box = (torch.eye(3, dtype=torch.float64, device=dev) * 3.0).reshape(1, 3, 3)
    atype = torch.tensor([[0, -1, 0, 1]], dtype=torch.int64, device=dev)  # 1 virtual
    ng_ref = build_neighbor_graph(coord, atype, box, 2.0)
    ng = nv_builder.build_neighbor_graph_nv(coord, atype, box, 2.0)
    assert _edge_multiset(ng) == _edge_multiset(ng_ref)
    ei = np.asarray(ng.edge_index.cpu())[:, np.asarray(ng.edge_mask.cpu())]
    at = atype.reshape(-1).cpu().numpy()
    assert np.all(at[ei[0]] >= 0) and np.all(at[ei[1]] >= 0)


@pytest.mark.parametrize("csr_mode", ["none", "views", "canonical"])
@pytest.mark.parametrize("exclude_pairs", [False, True])
def test_nv_pair_exclusion_matches_dense(csr_mode: str, exclude_pairs: bool) -> None:
    dev = torch.device("cuda")
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 1.1, 0.0], [1.2, 1.0, 0.0]]],
        dtype=torch.float64,
        device=dev,
    )
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=dev)
    box = (torch.eye(3, dtype=torch.float64, device=dev) * 3.0).reshape(1, 3, 3)
    pair_excl = PairExcludeMask(2, [(0, 1), (1, 0)]) if exclude_pairs else None
    expected = build_neighbor_graph(
        coord,
        atype,
        box,
        2.0,
        pair_excl=pair_excl,
    )
    actual = nv_builder.build_neighbor_graph_nv(
        coord,
        atype,
        box,
        2.0,
        pair_excl=pair_excl,
        with_csr=csr_mode != "none",
        canonicalize=csr_mode == "canonical",
    )
    assert _edge_multiset(actual) == _edge_multiset(expected)
    if csr_mode != "none":
        assert_csr_consistent(actual)


def test_nv_search_empty_batch():
    coord = torch.empty((0, 3), device="cuda", dtype=torch.float64)
    cell = coord.reshape(0, 3, 3)
    counts = torch.empty(0, device="cuda", dtype=torch.int64)
    wrapped, box, matrix, neighbors, shifts = nv_builder.nv_search_matrix(
        coord, cell, 2.0, 64, n_node=counts
    )
    assert wrapped.shape == coord.shape
    assert box.shape == cell.shape
    assert matrix.shape == (0, 64)
    assert neighbors.shape == (0,)
    assert shifts.shape == (0, 64, 3)


@pytest.mark.parametrize("sizes", [(), (8, 7), (75000, 0, 1), (25000, 24999) * 4])
def test_packed_periodic_gradients(sizes):
    counts = torch.tensor(sizes, device="cuda", dtype=torch.int64)
    coord = (
        torch.linspace(-3.1, 4.7, sum(sizes) * 3, device="cuda", dtype=torch.float64)
        .reshape(-1, 3)
        .requires_grad_()
    )
    cell = (
        torch.tensor(
            [[2.0, 0.0, 0.0], [0.1, 2.3, 0.0], [0.0, 0.3, 1.9]],
            device="cuda",
            dtype=coord.dtype,
        )
        .repeat(len(sizes), 1, 1)
        .requires_grad_()
    )
    frame = torch.arange(len(sizes), device="cuda").repeat_interleave(counts)
    fractional = torch.bmm(coord[:, None], torch.linalg.inv(cell)[frame])
    expected = torch.bmm(fractional.remainder(1.0), cell[frame]).squeeze(1)
    actual = nv_builder._normalize_packed_coord(coord, cell, counts, frame, list(sizes))
    torch.testing.assert_close(actual, expected)

    def gradients(value):
        return torch.autograd.grad(value.square().sum(), (coord, cell))

    torch.testing.assert_close(gradients(actual), gradients(expected))
