# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dedicated unit tests for the native-ragged CUDA NV NeighborGraph builder.

Verifies CPU fallback safety, CUDA parity of ``build_ragged_neighbor_graph_nv``
against ``build_neighbor_graph_nv`` across native-fill and ``nvalchemiops``
matrix-decode regimes, FP64 periodic wrap precision, CSR views, pair exclusions,
coordinate/box gradients, empty-batch autograd preservation, non-contiguous
tensor handling, and ``n_node`` sum mismatch detection.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.execution.neighbor import (
    ragged_nv_graph,
)
from deepmd.execution.neighbor.graph_builder import (
    _build_ragged_neighbor_graph_padded,
    build_ragged_neighbor_graph,
)
from deepmd.execution.neighbor.nv_graph_builder import (
    build_neighbor_graph_nv,
)
from deepmd.execution.neighbor.nv_nlist import (
    is_nv_available,
)
from deepmd.execution.neighbor.ragged_nv_graph import (
    build_canonical_graph_nv,
    build_ragged_neighbor_graph_nv,
)

from ...common.dpmodel.test_neighbor_graph import (
    assert_csr_consistent,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

_REQUIRES_CUDA_NV = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_nv_available()),
    reason="ragged NV graph parity tests require CUDA + nvalchemi-toolkit-ops",
)
_REQUIRES_CUDA_OPS = pytest.mark.skipif(
    not (torch.cuda.is_available() and ragged_nv_graph._cuda_ops_available()),
    reason="requires CUDA + AOT deepmd::ragged_nv_* kernels",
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


def _assert_grad_close(act: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
    ref_scale = float(ref.abs().max().item()) if ref.numel() > 0 else 0.0
    torch.testing.assert_close(act, ref, rtol=tol, atol=max(tol, tol * ref_scale))


def _build_nv_reference(
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExcludeMask | None = None,
    *,
    with_csr: bool = False,
) -> NeighborGraph:
    """Build the rectangular ``build_neighbor_graph_nv`` reference on the flat axis."""
    counts = n_node.tolist()
    if counts and len(set(counts)) == 1:
        nf, nloc = len(counts), int(counts[0])
        return build_neighbor_graph_nv(
            coord.reshape(nf, nloc, 3),
            atype.reshape(nf, nloc),
            box,
            rcut,
            pair_excl=pair_excl,
            with_csr=with_csr,
        )
    return _build_ragged_neighbor_graph_padded(
        "nv", coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
    )


def _make_noncontiguous(
    tensor: torch.Tensor, *, requires_grad: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(backing, strided_view)`` with ``not strided_view.is_contiguous()``."""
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
    node_weight = 1.0 + 0.17 * src + 0.31 * dst
    r2 = (ev * ev).sum(dim=-1)
    return (node_weight * (torch.sin(ev @ w) + 0.5 * r2)).sum()


def _make_ragged_batch(
    regime: str, dtype: torch.dtype, device: torch.device, *, seed: int = 17
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    """Build deterministic ragged batches covering native-fill and matrix-decode paths."""
    rng = np.random.default_rng(seed)
    shift_lim = 200 if dtype == torch.float64 else 8
    boxes: np.ndarray | None = None

    if regime == "ortho_native":
        n_nodes, rcut = [7, 0, 11, 5], 2.6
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
    elif regime == "triclinic_native":
        n_nodes, rcut = [36, 36], 2.6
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
    elif regime == "nonperiodic_native":
        n_nodes, rcut = [9, 0, 35], 2.6
        coords = [rng.uniform(-4.0, 4.0, (n, 3)) for n in n_nodes]
    elif regime == "many_images_native":
        # One atom in a skew cell spans 4,455 images, with fewer candidate
        # pairs than a 200-atom frame with a 3 x 3 x 3 image stencil.
        n_nodes, rcut = [1, 8], 4.15
        boxes = np.array(
            [
                [[8.0, 0.0, 0.0], [128.0, 1.0, 0.0], [0.0, 0.0, 32.0]],
                np.diag([9.0, 9.0, 9.0]),
            ]
        )
        coords = [
            rng.uniform(0.05, 0.95, (n, 3)) @ boxes[i] for i, n in enumerate(n_nodes)
        ]
    elif regime == "mixed_periodic_native":
        n_nodes, rcut = [7, 0, 1300, 11], 2.0
        boxes = np.stack([np.eye(3) * length for length in (5, 5, 32, 6)])
        coords = [
            rng.uniform(0.05, 0.95, (n, 3)) @ boxes[i] for i, n in enumerate(n_nodes)
        ]
    elif regime == "mixed_nonperiodic_native":
        n_nodes, rcut = [1050, 0, 9], 2.5
        coords = [rng.uniform(0.0, 25.0, (n, 3)) for n in n_nodes]
    elif regime == "large_periodic_matrix":
        # widest=600 > _NATIVE_MAX_ATOMS_PBC (512) forces the nvalchemiops matrix path.
        n_nodes, rcut = [600], 2.0
        boxes = np.diag([16.0, 16.0, 16.0])[None]
        coords = [rng.uniform(0.5, 15.5, (600, 3))]
    elif regime == "skewed_periodic_matrix":
        # Power-of-2 skewed box gives total_sh=2277, max_work=20*2277=45540 > 32768.
        # Non-integer rcut=4.15 avoids exact d==4.0 self-images along (0, 1, 0).
        n_nodes, rcut = [20], 4.15
        boxes = np.array([[[8.0, 0.0, 0.0], [64.0, 1.0, 0.0], [0.0, 0.0, 32.0]]])
        coords = [rng.uniform(0.05, 0.95, (20, 3)) @ boxes[0]]
    elif regime == "large_nonperiodic_matrix":
        # widest=1050 > _NATIVE_MAX_ATOMS_NOPBC (1024) forces the nvalchemiops matrix path.
        n_nodes, rcut = [1050], 2.5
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
    )


# ============================================================================
# 1. CPU Fallback Safety (runs even without CUDA)
# ============================================================================


@pytest.mark.parametrize("periodic", [False, True])
def test_cpu_fallback_without_cuda(
    periodic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPU inputs route cleanly to the padded fallback without touching CUDA ops."""
    regime = "ortho_native" if periodic else "nonperiodic_native"
    coord, atype, n_node, box, rcut = _make_ragged_batch(
        regime, torch.float64, torch.device("cpu"), seed=21
    )
    fallback_called = False
    real_fallback = ragged_nv_graph._fallback_padded

    def _spy_fallback(*args: Any, **kwargs: Any) -> NeighborGraph:
        nonlocal fallback_called
        fallback_called = True
        if is_nv_available():
            return real_fallback(*args, **kwargs)
        return build_ragged_neighbor_graph("dense", *args, **kwargs)

    monkeypatch.setattr(ragged_nv_graph, "_fallback_padded", _spy_fallback)
    actual = build_ragged_neighbor_graph_nv(
        coord, atype, n_node, box, rcut, None, with_csr=True
    )
    assert fallback_called and actual.edge_vec.device.type == "cpu"
    expected = build_ragged_neighbor_graph(
        "dense", coord, atype, n_node, box, rcut, None, with_csr=True
    )
    _assert_edge_multiset_close(actual, expected, atol=1e-10)
    assert_csr_consistent(actual)


# ============================================================================
# 2. CUDA Parity: Native-Fill & Matrix-Decode Regimes, CSR, Exclusion, Grads
# ============================================================================


@_REQUIRES_CUDA_NV
@pytest.mark.parametrize(
    ("regime", "expect_matrix"),
    [
        ("ortho_native", False),
        ("triclinic_native", False),
        ("many_images_native", False),
        ("nonperiodic_native", False),
        ("mixed_periodic_native", False),
        ("mixed_nonperiodic_native", False),
        ("large_periodic_matrix", True),
        ("skewed_periodic_matrix", True),
        ("large_nonperiodic_matrix", True),
    ],
)
# CSR construction consumes the integer search result after dispatch.
@pytest.mark.parametrize(
    ("dtype", "with_csr"), [(torch.float32, False), (torch.float64, True)]
)
def test_cuda_parity_native_and_matrix_regimes(
    regime: str,
    expect_matrix: bool,
    dtype: torch.dtype,
    with_csr: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ragged NV CUDA parity against ``build_neighbor_graph_nv`` across regimes."""
    coord, atype, n_node, box, rcut = _make_ragged_batch(
        regime, dtype, torch.device("cuda")
    )
    matrix_calls = 0
    real_matrix = ragged_nv_graph._search_and_decode_nv_matrix

    def _spy_matrix(*args: Any, **kwargs: Any) -> Any:
        nonlocal matrix_calls
        matrix_calls += 1
        return real_matrix(*args, **kwargs)

    monkeypatch.setattr(ragged_nv_graph, "_search_and_decode_nv_matrix", _spy_matrix)
    actual = build_ragged_neighbor_graph_nv(
        coord, atype, n_node, box, rcut, None, with_csr=with_csr
    )
    expected = _build_nv_reference(
        coord, atype, n_node, box, rcut, None, with_csr=with_csr
    )
    if ragged_nv_graph._cuda_ops_available():
        assert matrix_calls == (1 if expect_matrix else 0)

    tol = 1e-10 if dtype == torch.float64 else 1e-4
    _assert_edge_multiset_close(actual, expected, atol=tol, rtol=tol)
    _assert_csr_fields(actual, with_csr=with_csr, expect_destination_sorted=True)
    torch.testing.assert_close(actual.n_node, expected.n_node)


@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
def test_compact_nv_preserves_images_and_empty_frame_offsets() -> None:
    """Both periodic self images and the final frame survive CSR omission."""
    coord = torch.zeros((3, 3), dtype=torch.float64, device="cuda")
    coord[2, 0] = 1.0
    box = torch.eye(3, dtype=coord.dtype, device=coord.device).repeat(3, 1, 1) * 8
    box[0, 0, 0] = 2.0
    counts = torch.tensor([1, 0, 2], device=coord.device)
    atype = torch.zeros(len(coord), dtype=torch.int64, device=coord.device)
    for with_source_csr in (False, True):
        graph = build_canonical_graph_nv(
            coord,
            atype,
            counts,
            box,
            2.1,
            with_source_csr=with_source_csr,
        )
        assert graph is not None
        assert graph.n_node.tolist() == [1, 0, 2]
        assert graph.source.tolist() == [0, 0, 2, 1]
        assert graph.destination_row_ptr.tolist() == [0, 2, 3, 4]
        assert sorted(graph.edge_vec[:, 0].tolist()) == [-2.0, -1.0, 1.0, 2.0]
        if with_source_csr:
            assert graph.source_row_ptr.tolist() == [0, 2, 3, 4]
            assert graph.source_order.tolist() == [0, 1, 3, 2]
        else:
            assert graph.source_row_ptr.tolist() == [0, 0]
            assert graph.source_order.tolist() == [0, 0]


@_REQUIRES_CUDA_NV
@pytest.mark.parametrize("nodes", [1050, 4096])
def test_mixed_cutoff_rounding(nodes: int) -> None:
    """Keep the FP32 cutoff convention of each NV search at a rounding tie."""
    n_node = torch.tensor([nodes, 1], device="cuda")
    atype = torch.zeros(nodes + 1, device="cuda", dtype=torch.long)
    coord = torch.zeros((nodes + 1, 3), dtype=torch.float32, device="cuda")
    coord[:, 0] = torch.arange(nodes + 1, device="cuda") * 5
    coord[1, 0] = 2.6
    expected = _build_nv_reference(coord, atype, n_node, None, 2.6)
    actual = build_ragged_neighbor_graph_nv(coord, atype, n_node, None, 2.6, None)
    _assert_edge_multiset_close(actual, expected, atol=0, rtol=0)


@_REQUIRES_CUDA_NV
def test_nonperiodic_cell_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell list can return shift storage even without a periodic cell."""
    coord, atype, n_node, box, rcut = _make_ragged_batch(
        "large_nonperiodic_matrix", torch.float64, torch.device("cuda")
    )
    expected = _build_nv_reference(coord, atype, n_node, box, rcut)
    monkeypatch.setattr(
        ragged_nv_graph, "choose_nv_nlist_method", lambda *a, **kw: "batch_cell_list"
    )
    actual = build_ragged_neighbor_graph_nv(coord, atype, n_node, box, rcut, None)
    _assert_edge_multiset_close(actual, expected, atol=1e-10, rtol=1e-10)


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
    actual = build_ragged_neighbor_graph_nv(c_act, atype, n_node, b_act, rcut, None)

    tol = 1e-10 if dtype == torch.float64 else 1e-4
    _assert_edge_multiset_close(actual, ref_base, atol=tol, rtol=tol)

    gc_base, _ = torch.autograd.grad(_perm_invariant_loss(ref_base), (c_base, b_base))
    _, gb_sh = torch.autograd.grad(_perm_invariant_loss(ref_sh), (c_sh_ref, b_sh_ref))
    gc_act, gb_act = torch.autograd.grad(_perm_invariant_loss(actual), (c_act, b_act))
    grad_tol = 1e-9 if dtype == torch.float64 else 5e-4
    _assert_grad_close(gc_act, gc_base, grad_tol)
    _assert_grad_close(gb_act, gb_sh, grad_tol)


@_REQUIRES_CUDA_NV
@pytest.mark.parametrize(
    "regime", ["triclinic_native", "skewed_periodic_matrix", "nonperiodic_native"]
)
@pytest.mark.parametrize(
    ("dtype", "with_csr"), [(torch.float32, True), (torch.float64, False)]
)
def test_cuda_pair_exclusion_parity(
    regime: str, dtype: torch.dtype, with_csr: bool
) -> None:
    """Verify ``pair_excl`` filtering matches ``build_neighbor_graph_nv`` and CSR."""
    coord, atype, n_node, box, rcut = _make_ragged_batch(
        regime, dtype, torch.device("cuda"), seed=31
    )
    pair_excl = PairExcludeMask(3, [(0, 1), (1, 0)])
    actual = build_ragged_neighbor_graph_nv(
        coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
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


@_REQUIRES_CUDA_NV
@pytest.mark.parametrize(
    "regime",
    [
        "ortho_native",
        "triclinic_native",
        "nonperiodic_native",
        "large_periodic_matrix",
        "skewed_periodic_matrix",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_grad_parity_coord_and_box(regime: str, dtype: torch.dtype) -> None:
    """Verify exact gradient parity on ``coord`` and ``box`` when ``need_grad=True``."""
    coord_raw, atype, n_node, box_raw, rcut = _make_ragged_batch(
        regime, dtype, torch.device("cuda"), seed=43
    )
    coord_ref = coord_raw.clone().requires_grad_(True)
    box_ref = box_raw.clone().requires_grad_(True) if box_raw is not None else None
    g_ref = _build_nv_reference(coord_ref, atype, n_node, box_ref, rcut)

    coord_act = coord_raw.clone().requires_grad_(True)
    box_act = box_raw.clone().requires_grad_(True) if box_raw is not None else None
    g_act = build_ragged_neighbor_graph_nv(
        coord_act, atype, n_node, box_act, rcut, None
    )

    tol = 1e-9 if dtype == torch.float64 else 5e-4
    _assert_edge_multiset_close(g_act, g_ref, atol=tol, rtol=tol)

    leaves_ref = (coord_ref, box_ref) if box_ref is not None else (coord_ref,)
    leaves_act = (coord_act, box_act) if box_act is not None else (coord_act,)
    grads_ref = torch.autograd.grad(_perm_invariant_loss(g_ref), leaves_ref)
    grads_act = torch.autograd.grad(_perm_invariant_loss(g_act), leaves_act)
    for ga, gr in zip(grads_act, grads_ref, strict=True):
        _assert_grad_close(ga, gr, tol)


# ============================================================================
# 3. Empty Batch Autograd Preservation
# ============================================================================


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
    """Verify ``nf==0`` / ``n_atoms==0`` preserves ``edge_vec`` autograd graph cleanly."""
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

    graph = build_ragged_neighbor_graph_nv(
        coord, atype, n_node, box, 2.5, None, with_csr=with_csr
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


# ============================================================================
# 4. Non-Contiguous / Strided Tensor Inputs (High-Level & Raw AOT CUDA Ops)
# ============================================================================


@_REQUIRES_CUDA_OPS
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("need_grad", [False, True])
def test_cuda_noncontiguous_inputs(
    periodic: bool, dtype: torch.dtype, need_grad: bool
) -> None:
    """Verify non-contiguous strided views match contiguous calls in Python and C++."""
    device = torch.device("cuda")
    regime = "triclinic_native" if periodic else "nonperiodic_native"
    coord_raw, atype_raw, n_node_raw, box_raw, rcut = _make_ragged_batch(
        regime, dtype, device, seed=59
    )

    def nc(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else _make_noncontiguous(t)[1]

    # 1. High-level build_ragged_neighbor_graph_nv
    if is_nv_available():
        coord_c = coord_raw.clone().requires_grad_(need_grad)
        box_c = (
            box_raw.clone().requires_grad_(need_grad) if box_raw is not None else None
        )
        g_c = build_ragged_neighbor_graph_nv(
            coord_c, atype_raw, n_node_raw, box_c, rcut, None, with_csr=True
        )

        coord_buf, coord_nc = _make_noncontiguous(coord_raw, requires_grad=need_grad)
        box_buf, box_nc = (
            _make_noncontiguous(box_raw, requires_grad=need_grad)
            if box_raw is not None
            else (None, None)
        )
        g_nc = build_ragged_neighbor_graph_nv(
            coord_nc, nc(atype_raw), nc(n_node_raw), box_nc, rcut, None, with_csr=True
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
                _assert_grad_close(gb[(slice(None, None, 2),) * gb.ndim], gc, gtol)

    # 2. Raw ragged_nv_prep_and_count & ragged_nv_fill_native
    box_nc_plain = nc(box_raw)
    prep_c = torch.ops.deepmd.ragged_nv_prep_and_count(
        coord_raw, atype_raw, n_node_raw, box_raw, rcut, need_grad
    )
    prep_nc = torch.ops.deepmd.ragged_nv_prep_and_count(
        nc(coord_raw), nc(atype_raw), nc(n_node_raw), box_nc_plain, rcut, need_grad
    )
    for t_nc, t_c in zip(prep_nc, prep_c, strict=True):
        assert torch.equal(t_nc, t_c)

    meta, bi, bp, cn, _, sr, _, cb, rp = prep_c
    e_valid = int(meta[6].item())
    fill_c = torch.ops.deepmd.ragged_nv_fill_native(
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
    fill_nc = torch.ops.deepmd.ragged_nv_fill_native(
        nc(cn),
        nc(bi),
        nc(bp),
        box_nc_plain,
        nc(sr) if periodic else None,
        nc(cb) if periodic else None,
        nc(rp),
        rcut,
        e_valid,
        need_grad,
    )
    for t_nc, t_c in zip(fill_nc, fill_c, strict=True):
        assert torch.equal(t_nc, t_c)

    # 3. Raw ragged_nv_scan_num_neighbors & ragged_nv_decode_matrix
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

    nn_nc = nc(nn_c)
    rp_c, max_c, ev_c = torch.ops.deepmd.ragged_nv_scan_num_neighbors(nn_c)
    rp_nc, max_nc, ev_nc = torch.ops.deepmd.ragged_nv_scan_num_neighbors(nn_nc)
    assert torch.equal(rp_nc, rp_c) and max_nc == max_c and ev_nc == ev_c

    dec_c = torch.ops.deepmd.ragged_nv_decode_matrix(
        nm_c, nn_c, shifts_dec, rp_c, cn_dec, cell_dec, bi_dec, int(ev_c), need_grad
    )
    dec_nc = torch.ops.deepmd.ragged_nv_decode_matrix(
        nc(nm_c),
        nn_nc,
        nc(shifts_dec),
        nc(rp_c),
        nc(cn_dec),
        nc(cell_dec),
        nc(bi_dec),
        int(ev_c),
        need_grad,
    )
    for t_nc, t_c in zip(dec_nc, dec_c, strict=True):
        assert torch.equal(t_nc, t_c)


# ============================================================================
# 5. sum(n_node) != n_atoms Mismatch Detection
# ============================================================================


@_REQUIRES_CUDA_OPS
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(
    ("n_node_vals", "n_atoms", "dtype"),
    [
        ([2, 1], 0, torch.float32),
        ([], 3, torch.float64),
        ([2, 3], 4, torch.float64),
        ([1, 2], 4, torch.float32),
    ],
)
def test_cuda_n_node_sum_mismatch_detection(
    periodic: bool, dtype: torch.dtype, n_node_vals: list[int], n_atoms: int
) -> None:
    """Verify ``sum(n_node) != n_atoms`` sets ``meta[4] & 2`` and rejects cleanly."""
    device = torch.device("cuda")
    nf = len(n_node_vals)
    coord = torch.zeros((n_atoms, 3), dtype=dtype, device=device)
    atype = torch.zeros((n_atoms,), dtype=torch.int64, device=device)
    n_node = torch.tensor(n_node_vals, dtype=torch.int64, device=device)
    box = (
        torch.eye(3, dtype=dtype, device=device).unsqueeze(0).repeat(nf, 1, 1) * 5.0
        if periodic
        else None
    )

    meta, *_ = torch.ops.deepmd.ragged_nv_prep_and_count(
        coord, atype, n_node, box, 2.5, False
    )
    assert (int(meta[4].item()) & 2) != 0, (
        f"Expected meta[4] & 2 != 0 for n_node={n_node_vals}, n_atoms={n_atoms}; "
        f"got meta={meta.tolist()}"
    )
    assert int(meta[6].item()) == 0
    if is_nv_available():
        with pytest.raises(RuntimeError, match=r"sum\(n_node\)"):
            build_ragged_neighbor_graph_nv(coord, atype, n_node, box, 2.5, None)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA_OPS)]
)
@pytest.mark.parametrize("count_dtype", [torch.int32, torch.int64])
def test_matrix_to_graph(device: str, count_dtype: torch.dtype) -> None:
    """Packing permits output overflow but requires complete input rows."""
    if not hasattr(torch.ops.deepmd, "nv_matrix_to_canonical_into"):
        pytest.skip("requires the native PT operator library")
    x = torch.tensor(
        [[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0], [4.0, 0, 0], [1.0, 1, 0]],
        device=device,
        dtype=torch.float64,
    )
    cell = x.new_tensor(
        [
            [[1.0, 0, 0], [0.25, 1.0, 0], [0, 0, 4.0]],
            [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]],
            [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]],
        ]
    )
    cell[1] = float("nan")
    cell[2, 1:] = float("nan")
    pbc = x.new_tensor([[1, 1, 1], [0, 0, 0], [1, 0, 0]], dtype=torch.bool)
    frame = x.new_tensor([0, 0, 0, 1, 1, 2], dtype=torch.int32)
    matrix = frame.new_tensor(
        [
            [0, 1, 2, -1, 6],
            [0, 2, 1, 3, -1],
            [1, 0, 0, 0, 0],
            [4, 3, 3, 3, 3],
            [3, 3, 3, 3, 3],
            [5, 5, 5, 5, 5],
        ]
    )
    shifts = matrix.new_zeros((*matrix.shape, 3))
    shifts[0, 0, 1] = shifts[5, 0, 0] = 1
    shifts[5, 1, 0] = 2  # The second image lies exactly on the cutoff.
    shifts[5, 2, 0] = 3  # The outer skin also contains a more distant image.
    degrees = frame.new_tensor([5, 5, 2, 1, 0, 3], dtype=count_dtype)
    types = frame.new_tensor([0, 0, 1, 0, 0, 0], dtype=torch.long)
    keep = torch.eye(2, device=device, dtype=torch.bool)

    def pack(
        counts: torch.Tensor, k: int, slots: int, canonical: bool
    ) -> tuple[torch.Tensor, ...]:
        n = len(counts)
        rows = types.new_empty(n + 1)
        src = types.new_empty(slots, dtype=torch.int32 if canonical else torch.long)
        vectors = x.new_empty(
            (slots, 3), dtype=torch.float32 if canonical else torch.float64
        )
        total = types.new_empty(())
        dst = types.new_empty(slots)
        mask = types.new_empty(slots, dtype=torch.bool)
        order = types.new_empty(slots)
        ptr = torch.empty_like(rows)
        torch.ops.deepmd.nv_matrix_to_canonical_into(
            x[:n],
            frame[:n],
            matrix[:n, :k].contiguous(),
            counts,
            shifts[:n, :k].contiguous(),
            cell,
            pbc,
            types[:n],
            keep if k else None,
            2.0,
            rows,
            src.view(torch.uint8).reshape(slots, 4) if canonical else src,
            vectors,
            total,
            None if canonical else dst,
            None if canonical else mask,
            None if canonical else ptr,
            None if canonical else order,
        )
        assert int(total) == (5 if n and k else 0)
        active = int(rows[-1])
        if not canonical:
            assert mask.tolist() == [True] * active + [False] * (slots - active)
            assert dst[active:].tolist() == src[active:].tolist()
            assert order.tolist() == ([0, 2, 1, 3, 4] if active else []) + list(
                range(active, slots)
            )
            assert ptr.tolist() == ([0, 2, 3, 3, 3, 4, 5] if active else [0] * (n + 1))
        return rows, src, vectors

    for n, k, s in [(0, 0, 2), (6, 0, 2), (6, 5, 2), (6, 5, 16)]:
        counts = degrees[:n] if k else degrees.new_zeros(n)
        for canonical in [True, False]:
            row, src, vec = pack(counts, k, s, canonical)
            active = 5 if s == 16 else 0
            assert row.tolist() == ([0, 2, 3, 3, 4, 4, 5] if active else [0] * (n + 1))
            if active:
                assert src[:5].tolist() == [0, 1, 0, 4, 5]
                assert vec[:5].tolist() == [
                    [0.25, 1, 0],
                    [1, 0, 0],
                    [-1, 0, 0],
                    [1, 0, 0],
                    [1, 0, 0],
                ]
            assert src[active:].tolist() == [i % max(1, n) for i in range(active, s)]
            assert not vec[active:].any()

    # A device assertion invalidates the CUDA context of the test process.
    if device == "cpu":
        overflow = 6 if count_dtype == torch.int32 else 2**32 + 1
        for k, count in [(5, -1), (5, overflow), (0, 1)]:
            degrees[0] = count
            with pytest.raises(RuntimeError, match="MATRIX num_neighbors"):
                pack(degrees, k, 16, True)
