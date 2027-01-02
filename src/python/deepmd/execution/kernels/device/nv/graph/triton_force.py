# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
"""Triton CSR reductions of edge gradients for first-order inference.

For an energy gradient ``g_e = dE / d(edge_vec_e)``, the two passes give

    ``F_k = sum_{dst(e)=k} g_e - sum_{src(e)=k} g_e``
    ``W_k = sum_{src(e)=k} (-g_e ⊗ edge_vec_e)``.

Each program owns one extended atom and accumulates in float64 without
materializing the per-edge virials. A CPU trace uses the same CSR rows.
"""

from __future__ import (
    annotations,
)

import torch
from torch import (
    Tensor,
)
from torch.library import (
    wrap_triton,
)

from deepmd.execution.runtime.target import (
    is_nvidia,
)

__all__ = [
    "FORCE_ASSEMBLY_TRITON_AVAILABLE",
    "edge_force_assembly",
]

try:
    import triton
    import triton.language as tl

    FORCE_ASSEMBLY_TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without triton
    FORCE_ASSEMBLY_TRITON_AVAILABLE = False


# ======================================================================
# Eager reference / fallback implementation
# ======================================================================
def _force_assembly_reference(
    g: Tensor,
    edge_vec: Tensor,
    edge_index: Tensor,
    dst_order: Tensor,
    dst_row_ptr: Tensor,
    src_order: Tensor,
    src_row_ptr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Eager ground truth built from the CSR topology via ``index_add``."""
    n_ext = dst_row_ptr.shape[0] - 1
    ar = torch.arange(n_ext, device=g.device, dtype=dst_order.dtype)
    dst = torch.repeat_interleave(ar, dst_row_ptr[1:] - dst_row_ptr[:-1])
    src = torch.repeat_interleave(ar, src_row_ptr[1:] - src_row_ptr[:-1])
    # The CSR rows may exclude a suffix of padded edge slots.
    position = torch.where((edge_index[0] != edge_index[1])[:, None], g, 0.0)
    g_dst = (
        position[: dst.shape[0]]
        if dst_order.numel() == 0
        else position.index_select(0, dst_order[: dst.shape[0]])
    )
    src_order = src_order[: src.shape[0]]
    g_src = g.index_select(0, src_order)
    force = g.new_zeros((n_ext, 3))
    force.index_add_(0, dst, g_dst)
    force.index_add_(0, src, -position.index_select(0, src_order))
    w_src = -torch.einsum(
        "ek,ej->ekj", g_src, edge_vec.index_select(0, src_order)
    ).reshape(-1, 9)
    virial = g.new_zeros((n_ext, 9))
    virial.index_add_(0, src, w_src)
    return force, virial


# ======================================================================
# Triton kernels
# ======================================================================
if FORCE_ASSEMBLY_TRITON_AVAILABLE:

    @triton.jit
    def _force_segment_kernel(
        g_ptr,  # (E, 3) per-edge energy gradient
        ev_ptr,  # (E, 3) per-edge displacement
        other_ptr,  # (E,) opposite endpoint in edge order
        order_ptr,  # (E,) edge ids sorted by the segment key
        row_ptr_ptr,  # (N_ext + 1,) CSR offsets into ``order``
        f_ptr,  # (N_ext, 3)
        w_ptr,  # (N_ext, 9)
        IDENTITY_ORDER: tl.constexpr,
        SOURCE: tl.constexpr,
    ):
        """One endpoint pass of the force / virial segment reduction.

        The virial lanes address the ``(3, 3)`` outer product through a
        padded 16-lane index ``(k, j) = (lane // 4, lane % 4)`` so both the
        force and virial rows stay vectorized; the outer product
        ``-g_k * v_j`` is recomputed per edge in registers and never
        materialized.  Accumulation runs in float64.
        """
        node = tl.program_id(0).to(tl.int64)
        beg = tl.load(row_ptr_ptr + node).to(tl.int64)
        end = tl.load(row_ptr_ptr + node + 1).to(tl.int64)
        kf = tl.arange(0, 4)  # force lanes (3 used)
        kw = tl.arange(0, 16)  # virial lanes (9 used)
        f_mask = kf < 3
        w_mask = ((kw // 4) < 3) & ((kw % 4) < 3)
        acc_f = tl.zeros((4,), dtype=tl.float64)
        if SOURCE:
            acc_w = tl.zeros((16,), dtype=tl.float64)
        for i in range(beg, end):
            e = i if IDENTITY_ORDER else tl.load(order_ptr + i).to(tl.int64)
            g_vec = tl.load(g_ptr + e * 3 + kf, mask=f_mask, other=0.0).to(tl.float64)
            acc_f += tl.where(tl.load(other_ptr + e) != node, g_vec, 0.0)
            if SOURCE:
                v_j = tl.load(ev_ptr + e * 3 + kw % 4, mask=(kw % 4) < 3, other=0.0).to(
                    tl.float64
                )
                g_k = tl.load(
                    g_ptr + e * 3 + kw // 4, mask=(kw // 4) < 3, other=0.0
                ).to(tl.float64)
                acc_w -= g_k * v_j
        w_col = (kw // 4) * 3 + (kw % 4)
        if SOURCE:
            f_prev = tl.load(f_ptr + node * 3 + kf, mask=f_mask, other=0.0).to(
                tl.float64
            )
            acc_f = f_prev - acc_f
        tl.store(f_ptr + node * 3 + kf, acc_f.to(f_ptr.dtype.element_ty), mask=f_mask)
        if SOURCE:
            tl.store(
                w_ptr + node * 9 + w_col,
                acc_w.to(w_ptr.dtype.element_ty),
                mask=w_mask,
            )


# ======================================================================
# Dispatch, operator registration and public API
# ======================================================================
def _use_triton(tensor: Tensor) -> bool:
    return (
        FORCE_ASSEMBLY_TRITON_AVAILABLE
        and is_nvidia(tensor.device)
        and tensor.dtype in (torch.float32, torch.float64)
    )


@torch.library.triton_op("sezm_triton::edge_force_assembly", mutates_args=())
def edge_force_assembly(
    g: Tensor,
    edge_vec: Tensor,
    edge_index: Tensor,
    dst_order: Tensor,
    dst_row_ptr: Tensor,
    src_order: Tensor,
    src_row_ptr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Assemble the extended force and per-atom virial from edge gradients.

    Parameters
    ----------
    g : Tensor
        Per-edge energy gradient ``dE / d(edge_vec)`` with shape (E, 3).
    edge_vec : Tensor
        Per-edge displacement vectors with shape (E, 3).
    edge_index : Tensor
        Source and destination indices with shape (2, E).
    dst_order, src_order : Tensor
        Edge ids sorted by destination / source extended index. An empty
        ``dst_order`` denotes destination-major edge storage.
    dst_row_ptr, src_row_ptr : Tensor
        CSR offsets into the respective order with shape (N_ext + 1,)
        over all extended atoms.

    Returns
    -------
    force : Tensor
        Extended force with shape (N_ext, 3).
    virial : Tensor
        Extended per-atom virial with shape (N_ext, 9), attributed in full to
        the source endpoint of each edge.
    """
    if not _use_triton(g):
        return _force_assembly_reference(
            g, edge_vec, edge_index, dst_order, dst_row_ptr, src_order, src_row_ptr
        )
    n_ext = dst_row_ptr.shape[0] - 1
    g, edge_vec = g.contiguous(), edge_vec.contiguous()
    force = torch.empty((n_ext, 3), dtype=g.dtype, device=g.device)
    virial = torch.empty((n_ext, 9), dtype=g.dtype, device=g.device)
    for order, row_ptr, source in (
        (dst_order, dst_row_ptr, False),
        (src_order, src_row_ptr, True),
    ):
        wrap_triton(_force_segment_kernel)[(n_ext,)](
            g,
            edge_vec,
            edge_index[int(source)].contiguous(),
            order.contiguous(),
            row_ptr.contiguous(),
            force,
            virial,
            IDENTITY_ORDER=not source and order.numel() == 0,
            SOURCE=source,
            num_warps=1,
            num_stages=2,
        )
    return force, virial


@edge_force_assembly.register_fake
def _(g, edge_vec, edge_index, dst_order, dst_row_ptr, src_order, src_row_ptr):
    n_ext = dst_row_ptr.shape[0] - 1
    return g.new_empty((n_ext, 3)), g.new_empty((n_ext, 9))
