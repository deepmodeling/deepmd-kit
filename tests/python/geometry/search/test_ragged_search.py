# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    compact_nodes,
)
from deepmd.execution.geometry.batch import (
    build_ragged_neighbor_graph,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.execution.search import nvalchemi_ragged as ragged_nv_graph
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.nvalchemi_matrix import (
    NV_NONPERIODIC_CELL_LIST_THRESHOLD,
    build_neighbor_graph_nv,
)
from tests.support.execution.edges import (
    assert_csr_consistent,
)

_REQUIRES_CUDA_NV = pytest.mark.skipif(
    not is_nv_available("cuda"),
    reason="ragged NV graph parity tests require CUDA + nvalchemi-toolkit-ops",
)

_REQUIRES_CUDA_OPS = pytest.mark.skipif(
    not (
        is_nvidia("cuda")
        and torch.cuda.is_available()
        and ragged_nv_graph.has_ragged_kernels()
    ),
    reason="requires CUDA + compiled ragged neighbor kernels",
)


def _assert_edge_multiset_close(
    actual: NeighborGraph, expected: NeighborGraph, *, atol: float, rtol: float = 0.0
) -> None:
    """Assert two graphs carry the same active ``(src, dst, edge_vec)`` multiset."""

    def _grouped(graph: NeighborGraph) -> dict[tuple[int, int], list[np.ndarray]]:
        mask = np.asarray(graph.edge_mask.detach().cpu(), dtype=bool)
        ei = np.asarray(graph.edge_index.detach().cpu())[:, mask]
        ev = np.asarray(graph.edge_vec.detach().cpu())[mask]
        groups: dict[tuple[int, int], list[np.ndarray]] = {}
        for idx in range(ei.shape[1]):
            groups.setdefault((int(ei[0, idx]), int(ei[1, idx])), []).append(ev[idx])
        return groups

    g_act, g_exp = _grouped(actual), _grouped(expected)
    assert set(g_act) == set(g_exp), (
        f"edge key mismatch: extra={len(set(g_act) - set(g_exp))}, "
        f"missing={len(set(g_exp) - set(g_act))}"
    )
    for key, act_vecs in g_act.items():
        exp_vecs = g_exp[key]
        assert len(act_vecs) == len(exp_vecs)
        if len(act_vecs) == 1:
            np.testing.assert_allclose(act_vecs[0], exp_vecs[0], rtol=rtol, atol=atol)
            continue
        remaining = list(exp_vecs)
        for vec in act_vecs:
            best = int(np.argmin([float(np.max(np.abs(vec - r))) for r in remaining]))
            np.testing.assert_allclose(vec, remaining.pop(best), rtol=rtol, atol=atol)


def _assert_csr_fields(
    graph: NeighborGraph, *, with_csr: bool, expect_destination_sorted: bool
) -> None:
    """Verify CSR attachment fields and consistency against ``edge_index``."""
    attrs = (
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
    )
    if not with_csr:
        assert all(a is None for a in attrs) and not graph.destination_sorted
        return
    assert all(a is not None for a in attrs)
    assert graph.destination_sorted is expect_destination_sorted
    assert_csr_consistent(graph)


def _build_nv_reference(
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None = None,
    *,
    with_csr: bool = False,
) -> NeighborGraph:
    """Build a rectangular reference with independent padding of every frame."""
    counts = n_node.tolist()
    positions = torch.nn.utils.rnn.pad_sequence(coord.split(counts), batch_first=True)
    types = torch.nn.utils.rnn.pad_sequence(
        atype.split(counts), batch_first=True, padding_value=-1
    )
    graph = build_neighbor_graph_nv(
        positions, types, box, rcut, pair_excl=pair_excl, with_csr=with_csr
    )
    return compact_nodes(graph, types.flatten() >= 0)[0]


def _make_noncontiguous(
    tensor: torch.Tensor, *, requires_grad: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the storage and a view strided along every dimension."""
    buf = torch.zeros(
        tuple(2 * s for s in tensor.shape), dtype=tensor.dtype, device=tensor.device
    )
    slices = (slice(None, None, 2),) * tensor.ndim
    buf[slices] = tensor.detach()
    if requires_grad:
        buf = buf.detach().requires_grad_(True)
    view = buf[slices]
    assert not view.is_contiguous() and torch.equal(view.detach(), tensor.detach())
    return buf, view


def _perm_invariant_loss(graph: NeighborGraph) -> torch.Tensor:
    """Order-invariant, asymmetric, anisotropic scalar loss on active edges."""
    mask = graph.edge_mask
    ev = graph.edge_vec[mask]
    src = graph.edge_index[0, mask].to(ev.dtype)
    dst = graph.edge_index[1, mask].to(ev.dtype)
    w = torch.tensor([1.3, -0.7, 2.1], dtype=ev.dtype, device=ev.device)
    # Coprime periods distinguish directions without scaling the error
    # budget with the number of nodes.
    node_weight = 1.0 + 0.17 * (src % 7) + 0.31 * (dst % 11)
    r2 = (ev * ev).sum(dim=-1)
    return (node_weight * (torch.sin(ev @ w) + 0.5 * r2)).sum()


def _make_ragged_batch(
    regime: str, dtype: torch.dtype, device: torch.device, *, seed: int = 17
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, float, str]:
    """Return the inputs and the expected native fill or matrix search.

    A large frame with a small companion can use native fill. The matrix
    cases contain a single nonempty frame with many atoms or many images.
    """
    rng = np.random.default_rng(seed)
    shift_lim = 200 if dtype == torch.float64 else 8
    boxes: np.ndarray | None = None

    if regime == "ortho":
        n_nodes, rcut, route = [7, 0, 11, 5], 2.6, "native"
        boxes = np.stack(
            [
                np.diag(d)
                for d in (
                    [4.5, 5.2, 4.8],
                    [5.0, 5.0, 5.0],
                    [5.4, 4.7, 5.1],
                    [4.6, 4.9, 5.3],
                )
            ]
        )
        coords = [
            (
                rng.uniform(0.05, 0.95, (n, 3))
                + rng.integers(-shift_lim, shift_lim + 1, (n, 3))
            )
            @ boxes[i]
            for i, n in enumerate(n_nodes)
        ]
    elif regime == "triclinic":
        n_nodes, rcut, route = [36, 36], 2.6, "native"
        boxes = np.stack(
            [
                np.array([[5.2, 0.0, 0.0], [1.3, 4.9, 0.0], [0.6, 0.9, 5.4]]),
                np.array([[4.8, 0.0, 0.0], [-1.1, 5.1, 0.0], [0.8, -0.7, 4.9]]),
            ]
        )
        coords = [
            (
                rng.uniform(0.05, 0.95, (n, 3))
                + rng.integers(-shift_lim, shift_lim + 1, (n, 3))
            )
            @ boxes[i]
            for i, n in enumerate(n_nodes)
        ]
    elif regime == "nonperiodic":
        n_nodes, rcut, route = [9, 0, 35], 2.6, "native"
        coords = [rng.uniform(-4.0, 4.0, (n, 3)) for n in n_nodes]
    elif regime == "many_images":
        # One atom in a skew cell spans 4,455 images, with fewer candidate
        # pairs than a 200-atom frame with a 3 x 3 x 3 image stencil.
        n_nodes, rcut, route = [1, 8], 4.15, "native"
        boxes = np.array(
            [
                [[8.0, 0.0, 0.0], [128.0, 1.0, 0.0], [0.0, 0.0, 32.0]],
                np.diag([9.0, 9.0, 9.0]),
            ]
        )
        coords = [
            rng.uniform(0.05, 0.95, (n, 3)) @ boxes[i] for i, n in enumerate(n_nodes)
        ]
    elif regime == "mixed_periodic":
        n_nodes, rcut, route = [7, 0, 1300, 11], 2.0, "native"
        boxes = np.stack([np.eye(3) * length for length in (5, 5, 32, 6)])
        coords = [
            rng.uniform(0.05, 0.95, (n, 3)) @ boxes[i] for i, n in enumerate(n_nodes)
        ]
    elif regime == "mixed_nonperiodic":
        n_nodes, rcut, route = [1050, 0, 9], 2.5, "native"
        coords = [rng.uniform(0.0, 25.0, (n, 3)) for n in n_nodes]
    elif regime == "large_periodic":
        n_nodes, rcut, route = [600], 2.0, "matrix"
        boxes = np.diag([16.0, 16.0, 16.0])[None]
        coords = [rng.uniform(0.5, 15.5, (600, 3))]
    elif regime == "skewed_periodic":
        # Non-integer rcut=4.15 avoids exact d==4.0 self-images along (0, 1, 0).
        n_nodes, rcut, route = [20], 4.15, "matrix"
        boxes = np.array([[[8.0, 0.0, 0.0], [64.0, 1.0, 0.0], [0.0, 0.0, 32.0]]])
        coords = [rng.uniform(0.05, 0.95, (20, 3)) @ boxes[0]]
    elif regime == "large_nonperiodic":
        n_nodes, rcut, route = [1050], 2.5, "matrix"
        coords = [rng.uniform(0.0, 25.0, (1050, 3))]
    else:
        raise ValueError(f"Unknown regime: {regime}")

    n_total = sum(n_nodes)
    coord_arr = (
        np.concatenate(coords, 0) if n_total else np.zeros((0, 3), dtype=np.float64)
    )
    return (
        torch.tensor(coord_arr, dtype=dtype, device=device),
        torch.tensor(rng.integers(0, 3, (n_total,), dtype=np.int64), device=device),
        torch.tensor(n_nodes, dtype=torch.int64, device=device),
        torch.tensor(boxes, dtype=dtype, device=device) if boxes is not None else None,
        rcut,
        route,
    )


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cpu",
            marks=(
                pytest.mark.cpu_ci,
                pytest.mark.skipif(
                    not is_nv_available("cpu"),
                    reason="NVALCHEMI CPU search unavailable",
                ),
            ),
        ),
        pytest.param("cuda", marks=(pytest.mark.cuda_ci, _REQUIRES_CUDA_NV)),
    ],
)
@pytest.mark.parametrize("periodic", [False, True])
def test_padded_fallback(
    device: str, periodic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without flat kernels the padded search preserves offsets and empty frames."""
    regime = "ortho" if periodic else "nonperiodic"
    coord, atype, n_node, box, rcut, _ = _make_ragged_batch(
        regime, torch.float64, torch.device(device), seed=21
    )
    monkeypatch.setattr(ragged_nv_graph, "has_ragged_kernels", lambda: False)
    actual = build_ragged_neighbor_graph(
        "nv", coord, atype, n_node, box, rcut, None, with_csr=True
    )
    assert actual.edge_vec.device == coord.device
    torch.testing.assert_close(actual.n_node, n_node)
    expected = build_ragged_neighbor_graph(
        "dense", coord, atype, n_node, box, rcut, None, with_csr=True
    )
    _assert_edge_multiset_close(actual, expected, atol=1e-10)
    assert_csr_consistent(actual)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize(
    "regime",
    [
        "ortho",
        "triclinic",
        "many_images",
        "nonperiodic",
        "mixed_periodic",
        "mixed_nonperiodic",
        "large_periodic",
        "skewed_periodic",
        "large_nonperiodic",
    ],
)
@pytest.mark.parametrize(
    ("dtype", "with_csr"), [(torch.float32, False), (torch.float64, True)]
)
def test_cuda_parity_native_and_matrix_regimes(
    regime: str, dtype: torch.dtype, with_csr: bool
) -> None:
    """The flat search must take the expected route and match a rectangular search."""
    coord, atype, n_node, box, rcut, route = _make_ragged_batch(
        regime, dtype, torch.device("cuda")
    )
    ops = torch.ops.deepmd
    with (
        patch.object(
            ops, "ragged_neighbor_edges", wraps=ops.ragged_neighbor_edges
        ) as fill,
        patch.object(
            ops, "neighbor_matrix_edges", wraps=ops.neighbor_matrix_edges
        ) as matrix,
        patch.object(
            ops, "ragged_neighbor_counts", wraps=ops.ragged_neighbor_counts
        ) as counts,
        patch.object(
            ops, "neighbor_matrix_offsets", wraps=ops.neighbor_matrix_offsets
        ) as offsets,
    ):
        actual = build_ragged_neighbor_graph(
            "nv", coord, atype, n_node, box, rcut, None, with_csr=with_csr
        )
    calls = {"native": (1, 0), "matrix": (0, 1)}
    assert (fill.call_count, matrix.call_count) == calls[route]
    counts.assert_called_once()
    assert offsets.called == (route == "matrix")
    expected = _build_nv_reference(coord, atype, n_node, box, rcut, with_csr=with_csr)
    tol = 1e-10 if dtype == torch.float64 else 1e-4
    _assert_edge_multiset_close(actual, expected, atol=tol, rtol=tol)
    _assert_csr_fields(actual, with_csr=with_csr, expect_destination_sorted=True)
    torch.testing.assert_close(actual.n_node, expected.n_node)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize("cell_list", [False, True])
def test_mixed_cutoff_rounding(cell_list: bool) -> None:
    """Changing only the companion frame cannot move a pair off the closed cutoff."""
    nodes = NV_NONPERIODIC_CELL_LIST_THRESHOLD - int(not cell_list)
    n_node = torch.tensor([2, nodes], device="cuda")
    atype = torch.zeros(nodes + 2, device="cuda", dtype=torch.long)
    coord = torch.zeros((nodes + 2, 3), dtype=torch.float32, device="cuda")
    coord[:, 0] = torch.arange(nodes + 2, device="cuda") * 5
    coord[1, 0] = 2.6
    expected = _build_nv_reference(coord, atype, n_node, None, 2.6)
    ops = torch.ops.deepmd
    with patch.object(
        ops, "ragged_neighbor_edges", wraps=ops.ragged_neighbor_edges
    ) as fill:
        actual = build_ragged_neighbor_graph(
            "nv", coord, atype, n_node, None, 2.6, None
        )
    fill.assert_called_once()
    edges = actual.edge_index[:, actual.edge_mask].T.tolist()
    assert sorted(edges) == [[0, 1], [1, 0]]
    _assert_edge_multiset_close(actual, expected, atol=0, rtol=0)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
def test_nonperiodic_cell_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell list can return shift storage even without a periodic cell."""
    coord, atype, n_node, box, rcut, _ = _make_ragged_batch(
        "large_nonperiodic", torch.float64, torch.device("cuda")
    )
    expected = _build_nv_reference(coord, atype, n_node, box, rcut)
    monkeypatch.setattr(
        "deepmd.execution.search.nvalchemi_matrix.choose_nv_nlist_method",
        lambda *a, **kw: "batch_cell_list",
    )
    actual = build_ragged_neighbor_graph("nv", coord, atype, n_node, box, rcut, None)
    _assert_edge_multiset_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_large_shift_fp64_wrap_precision(dtype: torch.dtype) -> None:
    """Verify coordinates shifted far outside ``[0, 1)^3`` wrap accurately in FP64."""
    device = torch.device("cuda")
    rng = np.random.default_rng(73)
    cell_np = np.array(
        [[[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [1.0, 1.0, 4.0]]], dtype=np.float64
    )
    base_np = rng.uniform(0.05, 0.95, (12, 3)) @ cell_np[0]
    shift_mag = 1000 if dtype == torch.float64 else 16
    shifted_np = base_np + rng.integers(-shift_mag, shift_mag + 1, (12, 3)) @ cell_np[0]

    atype = torch.arange(12, dtype=torch.int64, device=device) % 3
    n_node = torch.tensor([12], dtype=torch.int64, device=device)
    rcut = 2.6

    c_base = torch.tensor(base_np, dtype=dtype, device=device).requires_grad_(True)
    b_base = torch.tensor(cell_np, dtype=dtype, device=device).requires_grad_(True)
    ref_base = _build_nv_reference(c_base, atype, n_node, b_base, rcut)

    c_sh_ref = torch.tensor(shifted_np, dtype=dtype, device=device).requires_grad_(True)
    b_sh_ref = torch.tensor(cell_np, dtype=dtype, device=device).requires_grad_(True)
    ref_sh = _build_nv_reference(c_sh_ref, atype, n_node, b_sh_ref, rcut)

    c_act = torch.tensor(shifted_np, dtype=dtype, device=device).requires_grad_(True)
    b_act = torch.tensor(cell_np, dtype=dtype, device=device).requires_grad_(True)
    actual = build_ragged_neighbor_graph("nv", c_act, atype, n_node, b_act, rcut, None)

    tol = 1e-10 if dtype == torch.float64 else 1e-4
    _assert_edge_multiset_close(actual, ref_base, atol=tol, rtol=tol)

    gc_base, _ = torch.autograd.grad(_perm_invariant_loss(ref_base), (c_base, b_base))
    _, gb_sh = torch.autograd.grad(_perm_invariant_loss(ref_sh), (c_sh_ref, b_sh_ref))
    gc_act, gb_act = torch.autograd.grad(_perm_invariant_loss(actual), (c_act, b_act))
    grad_tol = 1e-9 if dtype == torch.float64 else 5e-4
    torch.testing.assert_close(gc_act, gc_base, rtol=grad_tol, atol=grad_tol)
    torch.testing.assert_close(gb_act, gb_sh, rtol=grad_tol, atol=grad_tol)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize("regime", ["triclinic", "skewed_periodic", "nonperiodic"])
@pytest.mark.parametrize(
    ("dtype", "with_csr"), [(torch.float32, True), (torch.float64, False)]
)
def test_cuda_pair_exclusion_parity(
    regime: str, dtype: torch.dtype, with_csr: bool
) -> None:
    """Verify ``pair_excl`` filtering matches ``build_neighbor_graph_nv`` and CSR."""
    coord, atype, n_node, box, rcut, _ = _make_ragged_batch(
        regime, dtype, torch.device("cuda"), seed=31
    )
    pair_excl = PairExclusions(3, [(0, 1), (1, 0)])
    actual = build_ragged_neighbor_graph(
        "nv", coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
    )
    expected = _build_nv_reference(
        coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
    )
    tol = 1e-10 if dtype == torch.float64 else 1e-4
    _assert_edge_multiset_close(actual, expected, atol=tol, rtol=tol)
    _assert_csr_fields(actual, with_csr=with_csr, expect_destination_sorted=False)

    mask = actual.edge_mask
    if mask.any():
        t_src, t_dst = (
            atype[actual.edge_index[0, mask]],
            atype[actual.edge_index[1, mask]],
        )
        assert not (((t_src == 0) & (t_dst == 1)) | ((t_src == 1) & (t_dst == 0))).any()


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize(
    "regime",
    [
        "ortho",
        "triclinic",
        "nonperiodic",
        "large_periodic",
        "skewed_periodic",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_grad_parity_coord_and_box(regime: str, dtype: torch.dtype) -> None:
    """Compare coordinate and lattice derivatives of a weighted edge sum."""
    coord_raw, atype, n_node, box_raw, rcut, _ = _make_ragged_batch(
        regime, dtype, torch.device("cuda"), seed=43
    )
    coord_ref = coord_raw.clone().requires_grad_(True)
    box_ref = box_raw.clone().requires_grad_(True) if box_raw is not None else None
    g_ref = _build_nv_reference(coord_ref, atype, n_node, box_ref, rcut)

    coord_act = coord_raw.clone().requires_grad_(True)
    box_act = box_raw.clone().requires_grad_(True) if box_raw is not None else None
    g_act = build_ragged_neighbor_graph(
        "nv", coord_act, atype, n_node, box_act, rcut, None
    )

    tol = 1e-9 if dtype == torch.float64 else 5e-4
    _assert_edge_multiset_close(g_act, g_ref, atol=tol, rtol=tol)

    leaves_ref = (coord_ref, box_ref) if box_ref is not None else (coord_ref,)
    leaves_act = (coord_act, box_act) if box_act is not None else (coord_act,)
    grads_ref = torch.autograd.grad(_perm_invariant_loss(g_ref), leaves_ref)
    grads_act = torch.autograd.grad(_perm_invariant_loss(g_act), leaves_act)
    for ga, gr in zip(grads_act, grads_ref, strict=True):
        torch.testing.assert_close(ga, gr, rtol=tol, atol=tol)
    incident = torch.zeros_like(atype, dtype=torch.bool)
    incident[g_ref.edge_index[:, g_ref.edge_mask]] = True
    assert torch.all(grads_act[0][~incident] == 0)
    if box_act is not None:
        assert torch.all(grads_act[1][n_node == 0] == 0)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize(
    ("nf", "periodic", "dtype", "with_csr"),
    [
        (0, True, torch.float32, True),
        (0, False, torch.float64, False),
        (2, True, torch.float64, False),
        (2, False, torch.float32, True),
    ],
)
def test_cuda_empty_batch_autograd_preservation(
    nf: int, periodic: bool, dtype: torch.dtype, with_csr: bool
) -> None:
    """Empty batches keep a differentiable edge vector with zero response."""
    device = torch.device("cuda")
    coord = torch.empty((0, 3), dtype=dtype, device=device, requires_grad=True)
    atype = torch.empty((0,), dtype=torch.int64, device=device)
    n_node = torch.zeros((nf,), dtype=torch.int64, device=device)
    box = (
        torch.eye(3, dtype=dtype, device=device)
        .unsqueeze(0)
        .expand(nf, 3, 3)
        .clone()
        .requires_grad_(True)
        if periodic
        else None
    )

    graph = build_ragged_neighbor_graph(
        "nv", coord, atype, n_node, box, 2.5, None, with_csr=with_csr
    )
    assert graph.edge_vec.requires_grad
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_mask.shape == (0,)
    assert graph.edge_vec.shape == coord.index_select(0, graph.edge_index[0]).shape
    _assert_csr_fields(graph, with_csr=with_csr, expect_destination_sorted=True)

    leaves = (coord, box) if box is not None else (coord,)
    for grad, leaf in zip(
        torch.autograd.grad((graph.edge_vec**2).sum(), leaves), leaves, strict=True
    ):
        assert grad.shape == leaf.shape and torch.all(grad == 0)


def _strided(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else _make_noncontiguous(t)[1]


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("need_grad", [False, True])
@_REQUIRES_CUDA_NV
def test_strided_graph_and_gradients(
    periodic: bool, dtype: torch.dtype, need_grad: bool
) -> None:
    device = torch.device("cuda")
    regime = "triclinic" if periodic else "nonperiodic"
    coord_raw, atype_raw, n_node_raw, box_raw, rcut, _ = _make_ragged_batch(
        regime, dtype, device, seed=59
    )

    coord_c = coord_raw.clone().requires_grad_(need_grad)
    box_c = box_raw.clone().requires_grad_(need_grad) if box_raw is not None else None
    g_c = build_ragged_neighbor_graph(
        "nv", coord_c, atype_raw, n_node_raw, box_c, rcut, None, with_csr=True
    )

    coord_buf, coord_nc = _make_noncontiguous(coord_raw, requires_grad=need_grad)
    box_buf, box_nc = (
        _make_noncontiguous(box_raw, requires_grad=need_grad)
        if box_raw is not None
        else (None, None)
    )
    g_nc = build_ragged_neighbor_graph(
        "nv",
        coord_nc,
        _strided(atype_raw),
        _strided(n_node_raw),
        box_nc,
        rcut,
        None,
        with_csr=True,
    )
    _assert_edge_multiset_close(g_nc, g_c, atol=0.0, rtol=0.0)
    assert_csr_consistent(g_nc)
    if need_grad:
        gtol = 1e-11 if dtype == torch.float64 else 1e-5
        leaves_c = (coord_c, box_c) if box_c is not None else (coord_c,)
        leaves_b = (coord_buf, box_buf) if box_buf is not None else (coord_buf,)
        for gb, gc in zip(
            torch.autograd.grad(_perm_invariant_loss(g_nc), leaves_b),
            torch.autograd.grad(_perm_invariant_loss(g_c), leaves_c),
            strict=True,
        ):
            # The lattice gradient accumulates all periodic images of a frame.
            atol = 5e-4 if gc.ndim == 3 and dtype == torch.float32 else gtol
            torch.testing.assert_close(
                gb[(slice(None, None, 2),) * gb.ndim], gc, rtol=gtol, atol=atol
            )


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("need_grad", [False, True])
def test_strided_native_count_and_fill(
    periodic: bool, dtype: torch.dtype, need_grad: bool
) -> None:
    device = torch.device("cuda")
    regime = "triclinic" if periodic else "nonperiodic"
    coord_raw, atype_raw, n_node_raw, box_raw, rcut, _ = _make_ragged_batch(
        regime, dtype, device, seed=59
    )

    box_nc_plain = _strided(box_raw)
    prep_c = torch.ops.deepmd.ragged_neighbor_counts(
        coord_raw, atype_raw, n_node_raw, box_raw, rcut, need_grad
    )
    prep_nc = torch.ops.deepmd.ragged_neighbor_counts(
        _strided(coord_raw),
        _strided(atype_raw),
        _strided(n_node_raw),
        box_nc_plain,
        rcut,
        need_grad,
    )
    for t_nc, t_c in zip(prep_nc, prep_c, strict=True):
        assert torch.equal(t_nc, t_c)

    meta, bi, bp, cn, _, sr, _, cb, rp = prep_c
    e_valid = int(meta[6].item())
    fill_c = torch.ops.deepmd.ragged_neighbor_edges(
        cn,
        bi,
        bp,
        box_raw,
        sr if periodic else None,
        cb if periodic else None,
        rp,
        rcut,
        e_valid,
        need_grad,
    )
    fill_nc = torch.ops.deepmd.ragged_neighbor_edges(
        _strided(cn),
        _strided(bi),
        _strided(bp),
        box_nc_plain,
        _strided(sr) if periodic else None,
        _strided(cb) if periodic else None,
        _strided(rp),
        rcut,
        e_valid,
        need_grad,
    )
    for t_nc, t_c in zip(fill_nc, fill_c, strict=True):
        assert torch.equal(t_nc, t_c)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("need_grad", [False, True])
def test_strided_matrix_scan_and_decode(
    periodic: bool, dtype: torch.dtype, need_grad: bool
) -> None:
    device = torch.device("cuda")
    n_atoms, cap = 6, 4
    nm_c = torch.tensor(
        [
            [1, 2, 0, 0],
            [0, 2, 0, 0],
            [0, 1, 0, 0],
            [4, 5, 0, 0],
            [3, 5, 0, 0],
            [3, 4, 0, 0],
        ],
        dtype=torch.int32,
        device=device,
    )
    nn_c = torch.tensor([2, 1, 2, 2, 1, 0], dtype=torch.int32, device=device)
    bi_dec = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device=device)
    cn_dec = torch.linspace(0.1, 1.8, n_atoms * 3, dtype=dtype, device=device).reshape(
        n_atoms, 3
    )
    cell_dec = (
        torch.eye(3, dtype=dtype, device=device).unsqueeze(0).repeat(2, 1, 1) * 4.0
        if periodic
        else None
    )
    shifts_dec = (
        torch.zeros((n_atoms, cap, 3), dtype=torch.int32, device=device)
        if periodic
        else None
    )
    if shifts_dec is not None:
        shifts_dec[0, 1] = torch.tensor([1, 0, -1], dtype=torch.int32, device=device)

    nn_nc = _strided(nn_c)
    rp_c, max_c, ev_c = torch.ops.deepmd.neighbor_matrix_offsets(nn_c)
    rp_nc, max_nc, ev_nc = torch.ops.deepmd.neighbor_matrix_offsets(nn_nc)
    assert torch.equal(rp_nc, rp_c) and max_nc == max_c and ev_nc == ev_c

    dec_c = torch.ops.deepmd.neighbor_matrix_edges(
        nm_c, nn_c, shifts_dec, rp_c, cn_dec, cell_dec, bi_dec, int(ev_c), need_grad
    )
    dec_nc = torch.ops.deepmd.neighbor_matrix_edges(
        _strided(nm_c),
        nn_nc,
        _strided(shifts_dec),
        _strided(rp_c),
        _strided(cn_dec),
        _strided(cell_dec),
        _strided(bi_dec),
        int(ev_c),
        need_grad,
    )
    for t_nc, t_c in zip(dec_nc, dec_c, strict=True):
        assert torch.equal(t_nc, t_c)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@pytest.mark.parametrize(
    ("n_node_vals", "n_atoms", "periodic", "error_bit"),
    [
        ([2, 1], 0, True, 2),
        ([], 3, False, 2),
        ([2, 3], 4, False, 2),
        ([1, 2], 4, True, 2),
        ([2**32 + 2], 2, False, 2),
        ([3, -1], 2, True, 4),
    ],
)
def test_cuda_invalid_frame_counts(
    n_node_vals: list[int], n_atoms: int, periodic: bool, error_bit: int
) -> None:
    """Reject count mismatches and negative counts before emitting edges."""
    device = torch.device("cuda")
    nf = len(n_node_vals)
    coord = torch.zeros((n_atoms, 3), dtype=torch.float64, device=device)
    atype = torch.zeros((n_atoms,), dtype=torch.int64, device=device)
    n_node = torch.tensor(n_node_vals, dtype=torch.int64, device=device)
    box = (
        torch.eye(3, dtype=coord.dtype, device=device).repeat(nf, 1, 1) * 5.0
        if periodic
        else None
    )

    meta, *_ = torch.ops.deepmd.ragged_neighbor_counts(
        coord, atype, n_node, box, 2.5, False
    )
    assert int(meta[4]) & error_bit
    assert int(meta[6]) == 0


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize("method", ["dense", "nv"])
def test_cuda_frame_count_diagnostics(method: str) -> None:
    """Distinguish an invalid frame from an incorrect batch total."""
    coord = torch.zeros((2, 3), device="cuda")
    atype = torch.zeros(2, dtype=torch.int64, device="cuda")
    for counts, message in (
        ([3, -1], "nonnegative frame counts"),
        ([2**32 + 2], r"sum\(n_node\).*do not sum to 2"),
    ):
        with pytest.raises(ValueError, match=message):
            build_ragged_neighbor_graph(
                method, coord, atype, atype.new_tensor(counts), None, 2.5, None
            )


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
def test_neighbor_scan_partial_block() -> None:
    """Preserve all preceding edges and a final count in a partial block."""
    counts = torch.zeros(4099, device="cuda", dtype=torch.int32)
    counts[[0, 1023, 1024, 4098]] = counts.new_tensor([1, 2, 3, 4])
    rows, maximum, total = torch.ops.deepmd.neighbor_matrix_offsets(counts)
    assert (maximum, total) == (4, 10)
    assert rows[0] == 0 and rows[-1] == total
    torch.testing.assert_close(rows.diff(), counts.long())


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
@pytest.mark.parametrize("method", ["dense", "nv"])
@pytest.mark.parametrize(
    ("length", "shell", "x"), [(17.0, 1, 17.0), (17.0, 1, -1e-18), (91 / 64, 3, -1e-18)]
)
def test_periodic_image_shells(
    method: str, length: float, shell: int, x: float
) -> None:
    """The per-frame shell must survive a wider batch and an exact face tie."""
    # In FP64, 17 * (1600 * (1 / 27200)) is just below one.
    # The exact face wraps to zero. A negative infinitesimal wraps to
    # the upper endpoint. At 91/64, multiplying by a rounded reciprocal
    # puts an exact three-shell cutoff just above three.
    cutoff = length * shell
    coord = torch.tensor([[0, 0, 0], [x, 0, 0]], device="cuda", dtype=torch.float64)
    atype = torch.zeros(2, device="cuda", dtype=torch.long)
    cell = torch.diag_embed(coord.new_tensor([[length, 40, 40], [length / 2, 40, 40]]))
    wrapped = [0.0, 0.0 if x == length else length]
    expected = []
    for src in range(2):
        for dst in range(2):
            for shift in range(-shell, shell + 1):
                dx = wrapped[src] + length * shift - wrapped[dst]
                if (src != dst or shift) and abs(dx) <= cutoff:
                    expected.append((src, dst, dx))
    for nf in (1, 2):
        graph = build_ragged_neighbor_graph(
            method, coord, atype, atype.new_tensor([2, 0][:nf]), cell[:nf], cutoff, None
        )
        src, dst = graph.edge_index[:, graph.edge_mask].tolist()
        dx = graph.edge_vec[graph.edge_mask, 0].tolist()
        assert sorted(zip(src, dst, dx, strict=True)) == sorted(expected)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
def test_nv_image_count_limit() -> None:
    """Reject excessive per-frame image counts before launching Toolkit-Ops."""
    coord = torch.zeros((1, 3), dtype=torch.float64, device="cuda")
    types = torch.zeros(1, dtype=torch.long, device="cuda")
    counts = types.new_ones(1)
    cell = torch.eye(3, dtype=coord.dtype, device=coord.device)[None]
    with patch("nvalchemiops.torch.neighbors.neighbor_list") as search:
        for length in (1e-3, 1e-23):
            with pytest.raises(ValueError, match="image"):
                build_ragged_neighbor_graph(
                    "nv", coord, types, counts, cell * length, 1.0, None
                )
            with pytest.raises(ValueError, match="image"):
                build_neighbor_graph_nv(coord[None], types[None], cell * length, 1.0)
        search.assert_not_called()

    # Scaling the cutoff with the lattice preserves six self images.
    for scale in (1.0, 2.0**-32):
        graph = build_ragged_neighbor_graph(
            "nv", coord, types, counts, cell * scale, scale, None
        )
        assert int(graph.edge_mask.sum()) == 6
