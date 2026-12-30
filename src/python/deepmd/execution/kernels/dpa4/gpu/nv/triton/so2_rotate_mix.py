# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202, RUF005
"""Rotate and mix SO(2) messages with one or two endpoints.

Each forward program gathers and rotates one edge message and writes
focus-major rows (F, E, (3 * lmax + 1) * Cf). The backward recomputes
rotations per edge or block of edges and reduces gradients in CSR order.
Each reduction program writes a distinct block of node gradients.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch
from torch import (
    Tensor,
)
from torch.library import (
    wrap_triton,
)

from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    compact_degree_kernel_size,
    destination_operand,
)
from deepmd.execution.kernels.dpa4.so2 import (
    value_wigner_operand,
)
from deepmd.execution.kernels.dpa4.topology import (
    cached_edge_csr,
)

from . import (
    TRITON_AVAILABLE,
    has_no_edges,
    supports_tensor,
)
from .indexing import (
    build_m_major_index,
)
from .radial_mix import (
    channel_basis_grad,
    radial_mix_backward_reference,
    radial_mix_reference,
)
from .second_order import (
    accumulate,
    trilinear_substitutions,
)
from .so2_rotation import (
    rotate_to_local_block,
    rotate_to_local_edge_grad,
    rotate_to_local_reference,
)
from .tile_configs import (
    rotate_mix_bwd_block_config,
    rotate_mix_fwd_config,
)
from .wigner_packed import (
    dense_to_packed,
    packed_to_dense,
    wigner_strides,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        SO2Convolution,
    )

_ROTATE_MIX_BWD_CONFIG = (1, 2)  # per-edge backward (warps, stages)


# ======================================================================
# Eager reference / fallback implementations
# ======================================================================
def _rotate_mix_reference(
    x: Tensor,
    src: Tensor,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
) -> Tensor:
    """Eager ground truth for ``so2_rotate_mix``.

    Rotates the gathered source features into the m-major ``mmax == 1``
    reduced layout, applies the radial degree mixing (rank-``R`` factorized
    kernel, or the degree-wise multiply when ``rank == 0``), and returns the
    focus-major ``(F, E, ROW)`` activation.
    """
    n_edge = src.shape[0]
    c_wide = x.shape[2]
    if wigner.dim() == 2:
        wigner = packed_to_dense(wigner, int(lmax))
    focus_dim = c_wide // n_focus
    dim = (lmax + 1) ** 2
    n_deg = lmax + 1
    reduced = 3 * lmax + 1
    coeff = build_m_major_index(lmax, 1, device=x.device)
    x_local = rotate_to_local_reference(x, src, wigner, coeff, dim)
    if rank == 0:
        # kc holds per-degree radial features (E, lmax+1, C_wide); each reduced
        # row is multiplied by the feature of its degree.
        rad = kc.view(n_edge, n_deg, c_wide)
        degree = torch.tensor(
            list(range(n_deg)) + 2 * list(range(1, n_deg)),
            device=x.device,
            dtype=torch.long,
        )
        y = x_local * rad.index_select(1, degree)
    else:
        y = radial_mix_reference(
            kc.view(n_edge, compact_degree_kernel_size(lmax, 1), rank),
            x_local,
            cb.view(rank, c_wide),
            lmax,
        )
    return (
        y.view(n_edge, reduced, n_focus, focus_dim)
        .permute(2, 0, 1, 3)
        .reshape(n_focus, n_edge, reduced * focus_dim)
        .contiguous()
    )


def _rotate_mix_backward_reference(
    grad_u: Tensor,
    x: Tensor,
    src: Tensor,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form eager backward of ``so2_rotate_mix``.

    Returns ``(grad_x_edge, grad_wigner, grad_kc)`` where ``grad_x_edge`` is
    the per-edge source gradient (the caller segment-sums it over ``src``).
    A closed form (not a nested ``autograd.grad``) is required because the
    backward operator is dispatched under ``_AutoDispatchBelowAutograd`` when
    the frozen force graph replays under ``torch.no_grad``.
    """
    n_edge = src.shape[0]
    c_wide = x.shape[2]
    packed = wigner.dim() == 2
    if packed:
        wigner = packed_to_dense(wigner, int(lmax))
    focus_dim = c_wide // n_focus
    dim = (lmax + 1) ** 2
    n_deg = lmax + 1
    reduced = 3 * lmax + 1
    coeff = build_m_major_index(lmax, 1, device=x.device)
    x_local = rotate_to_local_reference(x, src, wigner, coeff, dim)

    g_y = (
        grad_u.view(n_focus, n_edge, reduced, focus_dim)
        .permute(1, 2, 0, 3)
        .reshape(n_edge, reduced, c_wide)
    )
    if rank == 0:
        rad = kc.view(n_edge, n_deg, c_wide)
        degree = torch.tensor(
            list(range(n_deg)) + 2 * list(range(1, n_deg)),
            device=x.device,
            dtype=torch.long,
        )
        g_local = g_y * rad.index_select(1, degree)
        prod = g_y * x_local
        grad_kc = prod[:, :n_deg].clone()
        grad_kc[:, 1:] += prod[:, n_deg : n_deg + lmax]
        grad_kc[:, 1:] += prod[:, n_deg + lmax :]
        grad_kc = grad_kc.reshape(kc.shape)
    else:
        grad_kc, g_local = radial_mix_backward_reference(
            g_y,
            kc.view(n_edge, compact_degree_kernel_size(lmax, 1), rank),
            x_local,
            cb.view(rank, c_wide),
            lmax,
        )
        grad_kc = grad_kc.reshape_as(kc)

    grad_x_edge, grad_wigner = rotate_to_local_edge_grad(
        g_local, x, src, wigner, coeff, dim
    )
    if packed:
        grad_wigner = dense_to_packed(grad_wigner, int(lmax))
    return grad_x_edge, grad_wigner, grad_kc


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _rotation_entry_offset(
        output_row,
        input_row,
        packed_index,
        row_stride,
        column_stride,
        PACKED: tl.constexpr,
    ):
        """Map a structural Wigner entry to dense or packed storage.

        The packed band order is defined in wigner_packed.
        """
        if PACKED:
            return packed_index * column_stride
        return output_row * row_stride + input_row * column_stride

    @triton.jit
    def _rotated_rows(
        x_base,
        xd_base,
        d_base,
        chan,
        cmask,
        x_sd,
        xd_sd,
        w_sr,
        w_sk,
        L: tl.constexpr,
        BC: tl.constexpr,
        HAS_DST: tl.constexpr,
        PACKED: tl.constexpr,
    ):
        """Gather both endpoints and return global rows and m-major reduced rows."""
        DIM: tl.constexpr = (L + 1) * (L + 1)
        xrows = ()
        for r in tl.static_range(DIM):
            xv = tl.load(x_base + r * x_sd + chan, mask=cmask, other=0.0).to(tl.float32)
            if HAS_DST:
                xv += tl.load(xd_base + r * xd_sd + chan, mask=cmask, other=0.0).to(
                    tl.float32
                )
            xrows = xrows + (xv,)
        rows0 = ()
        rows_m = ()
        rows_p = ()
        for l in tl.static_range(L + 1):
            base = l * l
            r0 = base + l
            acc0 = tl.zeros((BC,), dtype=tl.float32)
            accm = tl.zeros((BC,), dtype=tl.float32)
            accp = tl.zeros((BC,), dtype=tl.float32)
            for j in tl.static_range(2 * l + 1):
                col = base + j
                xv = xrows[l * l + j]
                acc0 += (
                    tl.load(
                        d_base
                        + _rotation_entry_offset(r0, col, col, w_sr, w_sk, PACKED)
                    )
                    * xv
                )
                if l >= 1:
                    accm += (
                        tl.load(
                            d_base
                            + _rotation_entry_offset(
                                r0 - 1, col, DIM + col - 1, w_sr, w_sk, PACKED
                            )
                        )
                        * xv
                    )
                    accp += (
                        tl.load(
                            d_base
                            + _rotation_entry_offset(
                                r0 + 1, col, 2 * DIM + col - 2, w_sr, w_sk, PACKED
                            )
                        )
                        * xv
                    )
            rows0 = rows0 + (acc0,)
            if l >= 1:
                rows_m = rows_m + (accm,)
                rows_p = rows_p + (accp,)
        return xrows, rows0 + rows_m + rows_p

    @triton.jit
    def _rotate_mix_fwd_kernel(
        x_ptr,  # (N, D, C_wide), strides (x_sn, x_sd, 1)
        src_ptr,  # (E,)
        w_ptr,  # (E, D_w, D_w) block-diagonal Wigner-D, D_w >= (L + 1)^2
        kc_ptr,  # (E, slots * RANK) or (E, L + 1, CW) at rank zero
        cb_ptr,  # (RANK, CW) channel basis (unread when RANK == 0)
        u_ptr,  # (F, E, ROW) focus-major output
        n_edge,
        x_sn,
        x_sd,
        w_se,  # Wigner strides: edge, row, column
        w_sr,
        w_sk,
        L: tl.constexpr,
        CF: tl.constexpr,
        CW: tl.constexpr,  # true C_wide; BC = next_power_of_2(CW) lanes with mask
        BC: tl.constexpr,
        RANK: tl.constexpr,
        KCW: tl.constexpr,
        PACKED: tl.constexpr,
        xd_ptr=None,  # (N, D, C_wide) destination operand, strides (xd_sn, xd_sd, 1)
        dst_ptr=None,  # (E,) destination endpoint
        xd_sn=0,
        xd_sd=0,
        src_stride=1,
        dst_stride=1,
        HAS_DST: tl.constexpr = False,
    ):
        """One program per edge, channels vectorized.

        The two-source variant adds the destination features before
        rotation. At rank zero each row scales by its radial feature.
        At positive rank slot s holds RANK coefficients starting at
        s * RANK, shared by both signs of the order. At rank one the
        channel basis factors out of the degree contraction.
        """
        NS0: tl.constexpr = L + 1
        RED: tl.constexpr = 3 * L + 1
        ROW: tl.constexpr = RED * CF

        edge = tl.program_id(0).to(tl.int64)
        chan = tl.arange(0, BC)
        cmask = chan < CW
        src = tl.load(src_ptr + edge * src_stride).to(tl.int64)
        x_base = x_ptr + src * x_sn
        d_base = w_ptr + edge * w_se
        xd_base = x_base
        if HAS_DST:
            xd_base = xd_ptr + tl.load(dst_ptr + edge * dst_stride).to(tl.int64) * xd_sn

        # === Phase 1. Rotate to the local frame (registers) ===
        _, xl = _rotated_rows(
            x_base,
            xd_base,
            d_base,
            chan,
            cmask,
            x_sd,
            xd_sd,
            w_sr,
            w_sk,
            L,
            BC,
            HAS_DST,
            PACKED,
        )

        # === Phase 2. Degree mix (or degree-wise multiply), store focus-major ===
        f_off = (chan // CF).to(tl.int64) * n_edge * ROW + edge * ROW + (chan % CF)
        if RANK == 0:
            rad_base = kc_ptr + edge * NS0 * CW
            for o in tl.static_range(NS0):
                rad = tl.load(rad_base + o * CW + chan, mask=cmask, other=0.0).to(
                    tl.float32
                )
                tl.store(u_ptr + f_off + o * CF, xl[o] * rad, mask=cmask)
            for o in tl.static_range(L):
                rad = tl.load(rad_base + (o + 1) * CW + chan, mask=cmask, other=0.0).to(
                    tl.float32
                )
                tl.store(u_ptr + f_off + (NS0 + o) * CF, xl[NS0 + o] * rad, mask=cmask)
                tl.store(
                    u_ptr + f_off + (NS0 + L + o) * CF,
                    xl[NS0 + L + o] * rad,
                    mask=cmask,
                )
            return
        cb = ()
        for r in tl.static_range(RANK):
            cb = cb + (
                tl.load(cb_ptr + r * CW + chan, mask=cmask, other=0.0).to(tl.float32),
            )
        kc_base = kc_ptr + edge * KCW
        if RANK == 1:
            for o in tl.static_range(NS0):
                acc = tl.zeros((BC,), dtype=tl.float32)
                for i in tl.static_range(NS0):
                    acc += tl.load(kc_base + i * NS0 + o) * xl[i]
                acc = acc * cb[0]
                tl.store(u_ptr + f_off + o * CF, acc, mask=cmask)
            for o in tl.static_range(L):
                accn = tl.zeros((BC,), dtype=tl.float32)
                accq = tl.zeros((BC,), dtype=tl.float32)
                for i in tl.static_range(L):
                    k_val = tl.load(kc_base + NS0 * NS0 + i * L + o)
                    accn += k_val * xl[NS0 + i]
                    accq += k_val * xl[NS0 + L + i]
                accn = accn * cb[0]
                accq = accq * cb[0]
                tl.store(u_ptr + f_off + (NS0 + o) * CF, accn, mask=cmask)
                tl.store(u_ptr + f_off + (NS0 + L + o) * CF, accq, mask=cmask)
        else:
            for o in tl.static_range(NS0):
                acc = tl.zeros((BC,), dtype=tl.float32)
                for i in tl.static_range(NS0):
                    keff = tl.zeros((BC,), dtype=tl.float32)
                    for r in tl.static_range(RANK):
                        keff += tl.load(kc_base + (i * NS0 + o) * RANK + r) * cb[r]
                    acc += keff * xl[i]
                tl.store(u_ptr + f_off + o * CF, acc, mask=cmask)
            for o in tl.static_range(L):
                accn = tl.zeros((BC,), dtype=tl.float32)
                accq = tl.zeros((BC,), dtype=tl.float32)
                for i in tl.static_range(L):
                    keff = tl.zeros((BC,), dtype=tl.float32)
                    for r in tl.static_range(RANK):
                        keff += (
                            tl.load(kc_base + (NS0 * NS0 + i * L + o) * RANK + r)
                            * cb[r]
                        )
                    accn += keff * xl[NS0 + i]
                    accq += keff * xl[NS0 + L + i]
                tl.store(u_ptr + f_off + (NS0 + o) * CF, accn, mask=cmask)
                tl.store(u_ptr + f_off + (NS0 + L + o) * CF, accq, mask=cmask)

    @triton.jit
    def _rotate_mix_bwd_kernel(
        gu_ptr,  # (F, E, ROW) upstream gradient (focus-major)
        x_ptr,
        src_ptr,
        w_ptr,
        kc_ptr,
        cb_ptr,
        gxe_ptr,  # (E, D, CW) per-edge node gradient (segment-summed by the caller)
        gw_ptr,  # (E, D, D) Wigner gradient (structural non-zeros; pre-zeroed)
        gkc_ptr,  # gradient of kc, same layout as kc
        n_edge,
        x_sn,
        x_sd,
        w_se,  # Wigner strides: edge, row, column
        w_sr,
        w_sk,
        gw_se,  # Wigner-gradient strides: edge, row, column
        gw_sr,
        gw_sk,
        L: tl.constexpr,
        CF: tl.constexpr,
        CW: tl.constexpr,
        BC: tl.constexpr,
        RANK: tl.constexpr,
        KCW: tl.constexpr,
        PACKED: tl.constexpr,
        xd_ptr=None,  # (N, D, CW) destination operand (HAS_DST)
        dst_ptr=None,  # (E,) destination endpoint (HAS_DST)
        xd_sn=0,
        xd_sd=0,
        src_stride=1,
        dst_stride=1,
        HAS_DST: tl.constexpr = False,
    ):
        """Backward of the fused front end (one program per edge).

        The rotated pre-mix rows are recomputed from ``x`` / ``W`` in
        registers (the program reads both anyway), so the forward saves no
        per-edge intermediate.  With ``HAS_DST`` the recomputed input row is
        the two-source sum ``x[src] + xd[dst]``; the per-edge node gradient is
        the cotangent of that sum and is reduced onto both endpoints outside.  The node gradient is written densely per edge
        and reduced by a segment sum outside: a direct row-atomic scatter
        serializes on the colliding edges of each atom.  ``RANK == 0``: the
        degree-kernel phase becomes the degree-wise product rule on the radial
        features.

        """
        NS0: tl.constexpr = L + 1
        RED: tl.constexpr = 3 * L + 1
        DIM: tl.constexpr = (L + 1) * (L + 1)
        ROW: tl.constexpr = RED * CF

        edge = tl.program_id(0).to(tl.int64)
        chan = tl.arange(0, BC)
        cmask = chan < CW
        src = tl.load(src_ptr + edge * src_stride).to(tl.int64)
        cb = ()
        for r in tl.static_range(RANK):
            cb = cb + (
                tl.load(cb_ptr + r * CW + chan, mask=cmask, other=0.0).to(tl.float32),
            )
        x_base = x_ptr + src * x_sn
        xd_base = x_base
        if HAS_DST:
            xd_base = xd_ptr + tl.load(dst_ptr + edge * dst_stride).to(tl.int64) * xd_sn
        d_base = w_ptr + edge * w_se
        if RANK == 0:
            kc_base = kc_ptr + edge * NS0 * CW
            gkc_base = gkc_ptr + edge * NS0 * CW
        else:
            kc_base = kc_ptr + edge * KCW
            gkc_base = gkc_ptr + edge * KCW
        f_off = (chan // CF).to(tl.int64) * n_edge * ROW + edge * ROW + (chan % CF)

        # === Phase 0. Recompute the rotated rows; load the upstream rows ===
        xrows, xl = _rotated_rows(
            x_base,
            xd_base,
            d_base,
            chan,
            cmask,
            x_sd,
            xd_sd,
            w_sr,
            w_sk,
            L,
            BC,
            HAS_DST,
            PACKED,
        )
        # At rank one the channel basis is folded into the upstream rows once;
        # the generic path applies cb inside the contractions.
        gy = ()
        for r in tl.static_range(RED):
            gval = tl.load(gu_ptr + f_off + r * CF, mask=cmask, other=0.0).to(
                tl.float32
            )
            if RANK == 1:
                gval = gval * cb[0]
            gy = gy + (gval,)

        # === Phase 1. Degree-kernel (or radial-feature) gradient ===
        if RANK == 0:
            tl.store(gkc_base + 0 * CW + chan, gy[0] * xl[0], mask=cmask)
            for d in tl.static_range(1, NS0):
                t = (
                    gy[d] * xl[d]
                    + gy[NS0 + d - 1] * xl[NS0 + d - 1]
                    + gy[NS0 + L + d - 1] * xl[NS0 + L + d - 1]
                )
                tl.store(gkc_base + d * CW + chan, t, mask=cmask)
        for i in tl.static_range(NS0 if RANK > 0 else 0):
            for o in tl.static_range(NS0):
                if RANK == 1:
                    tl.store(gkc_base + i * NS0 + o, tl.sum(gy[o] * xl[i]))
                else:
                    t = gy[o] * xl[i]
                    for r in tl.static_range(RANK):
                        tl.store(
                            gkc_base + (i * NS0 + o) * RANK + r,
                            tl.sum(t * cb[r]),
                        )
        for i in tl.static_range(L if RANK > 0 else 0):
            for o in tl.static_range(L):
                if RANK == 1:
                    tl.store(
                        gkc_base + NS0 * NS0 + i * L + o,
                        tl.sum(gy[NS0 + o] * xl[NS0 + i])
                        + tl.sum(gy[NS0 + L + o] * xl[NS0 + L + i]),
                    )
                else:
                    t = gy[NS0 + o] * xl[NS0 + i] + gy[NS0 + L + o] * xl[NS0 + L + i]
                    for r in tl.static_range(RANK):
                        tl.store(
                            gkc_base + (NS0 * NS0 + i * L + o) * RANK + r,
                            tl.sum(t * cb[r]),
                        )

        # === Phase 2. Rotation backward with g_local formed on the fly ===
        gd_base = gw_ptr + edge * gw_se
        for l in tl.static_range(L + 1):
            base = l * l
            r0 = base + l
            g0 = tl.zeros((BC,), dtype=tl.float32)
            if RANK == 0:
                rad_l = tl.load(kc_base + l * CW + chan, mask=cmask, other=0.0).to(
                    tl.float32
                )
                g0 = gy[l] * rad_l
            for o in tl.static_range(NS0 if RANK > 0 else 0):
                if RANK == 1:
                    g0 += tl.load(kc_base + l * NS0 + o) * gy[o]
                else:
                    keff = tl.zeros((BC,), dtype=tl.float32)
                    for r in tl.static_range(RANK):
                        keff += tl.load(kc_base + (l * NS0 + o) * RANK + r) * cb[r]
                    g0 += keff * gy[o]
            gm = tl.zeros((BC,), dtype=tl.float32)
            gp = tl.zeros((BC,), dtype=tl.float32)
            if l >= 1:
                if RANK == 0:
                    gm = gy[NS0 + l - 1] * rad_l
                    gp = gy[NS0 + L + l - 1] * rad_l
                for o in tl.static_range(L if RANK > 0 else 0):
                    if RANK == 1:
                        k_val = tl.load(kc_base + NS0 * NS0 + (l - 1) * L + o)
                        gm += k_val * gy[NS0 + o]
                        gp += k_val * gy[NS0 + L + o]
                    else:
                        keff = tl.zeros((BC,), dtype=tl.float32)
                        for r in tl.static_range(RANK):
                            keff += (
                                tl.load(
                                    kc_base + (NS0 * NS0 + (l - 1) * L + o) * RANK + r
                                )
                                * cb[r]
                            )
                        gm += keff * gy[NS0 + o]
                        gp += keff * gy[NS0 + L + o]
            for j in tl.static_range(2 * l + 1):
                col = base + j
                xv = xrows[l * l + j]
                w0 = tl.load(
                    d_base + _rotation_entry_offset(r0, col, col, w_sr, w_sk, PACKED)
                )
                gx_row = w0 * g0
                tl.store(
                    gd_base
                    + _rotation_entry_offset(r0, col, col, gw_sr, gw_sk, PACKED),
                    tl.sum(g0 * xv),
                )
                if l >= 1:
                    wmv = tl.load(
                        d_base
                        + _rotation_entry_offset(
                            r0 - 1, col, DIM + col - 1, w_sr, w_sk, PACKED
                        )
                    )
                    wpv = tl.load(
                        d_base
                        + _rotation_entry_offset(
                            r0 + 1, col, 2 * DIM + col - 2, w_sr, w_sk, PACKED
                        )
                    )
                    gx_row += wmv * gm + wpv * gp
                    tl.store(
                        gd_base
                        + _rotation_entry_offset(
                            r0 - 1, col, DIM + col - 1, gw_sr, gw_sk, PACKED
                        ),
                        tl.sum(gm * xv),
                    )
                    tl.store(
                        gd_base
                        + _rotation_entry_offset(
                            r0 + 1, col, 2 * DIM + col - 2, gw_sr, gw_sk, PACKED
                        ),
                        tl.sum(gp * xv),
                    )
                tl.store(
                    gxe_ptr + edge * DIM * CW + col * CW + chan, gx_row, mask=cmask
                )

    @triton.jit
    def _rotate_mix_bwd_block_kernel(
        gu_ptr,  # (F, E, ROW) upstream gradient (focus-major)
        x_ptr,  # (N, D, CW) node features
        src_ptr,  # (E,)
        w_ptr,  # (E, D, D) dense or (E, 3 * D - 2) packed Wigner rows
        kc_ptr,  # (E, slots * RANK) or (E, L + 1, CW) at rank zero
        cb_ptr,  # (RANK, CW) or flattened, unused at rank zero
        gxe_ptr,  # (E, D, CW) per-edge node gradient out
        gw_ptr,  # Wigner gradient, dense or packed as for w_ptr
        gkc_ptr,  # gradient of kc out, same layout as kc
        n_edge,
        x_sn,
        x_sd,
        w_se,  # Wigner strides: edge, row, column
        w_sr,
        w_sk,
        gw_se,  # Wigner-gradient strides: edge, row, column
        gw_sr,
        gw_sk,
        L: tl.constexpr,
        CF: tl.constexpr,
        CW: tl.constexpr,
        BC: tl.constexpr,  # next power of two >= CW (vector lane count)
        RANK: tl.constexpr,
        KCW: tl.constexpr,
        BLOCK_E: tl.constexpr,
        PACKED: tl.constexpr,
        xd_ptr=None,  # (N, D, CW) destination operand (HAS_DST)
        dst_ptr=None,  # (E,) destination endpoint (HAS_DST)
        xd_sn=0,
        xd_sd=0,
        src_stride=1,
        dst_stride=1,
        HAS_DST: tl.constexpr = False,
    ):
        """Edge-block variant of the rotate+mix backward.

        Each program processes BLOCK_E edges, reducing over the channel
        axis with a mask on the final tile. Rank one folds the basis into
        the upstream rows. Higher ranks contract each basis row separately.
        """
        NS0: tl.constexpr = L + 1
        RED: tl.constexpr = 3 * L + 1
        DIM: tl.constexpr = (L + 1) * (L + 1)
        ROW: tl.constexpr = RED * CF
        PADDED: tl.constexpr = BC != CW

        pid = tl.program_id(0)
        offs_e = (pid * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
        e_mask = offs_e < n_edge
        eq = tl.where(e_mask, offs_e, 0)
        chan = tl.arange(0, BC)
        if PADDED:
            c_mask = chan < CW
            em = e_mask[:, None] & c_mask[None, :]
            chan_c = tl.where(c_mask, chan, 0)
        else:
            em = e_mask[:, None]
            chan_c = chan

        src = tl.load(src_ptr + eq * src_stride, mask=e_mask, other=0).to(tl.int64)
        x_base = x_ptr + (src * x_sn)[:, None]
        xd_base = x_base
        if HAS_DST:
            dnode = tl.load(dst_ptr + eq * dst_stride, mask=e_mask, other=0).to(
                tl.int64
            )
            xd_base = xd_ptr + (dnode * xd_sn)[:, None]
        d_base = w_ptr + eq * w_se
        gd_base = gw_ptr + eq * gw_se
        gxe_base = gxe_ptr + (eq * DIM * CW)[:, None]
        if RANK == 0:
            kc_base = kc_ptr + (eq * NS0 * CW)[:, None]
            gkc_base = gkc_ptr + (eq * NS0 * CW)[:, None]
        else:
            kc_base = kc_ptr + eq * KCW
            gkc_base = gkc_ptr + eq * KCW

        # Focus-major upstream offset of channel c = f * CF + cf.
        f_off = (
            gu_ptr
            + ((chan_c // CF).to(tl.int64) * n_edge * ROW + (chan_c % CF))[None, :]
            + (eq * ROW)[:, None]
        )

        # === Phase 0. Upstream rows (channel basis folded once at rank one) ===
        gy = ()
        if RANK == 1:
            cbv = tl.load(cb_ptr + chan, mask=(chan < CW), other=0.0)[None, :]
        else:
            cbs = ()
            for r in tl.static_range(RANK):
                cbs = cbs + (
                    tl.load(cb_ptr + r * CW + chan, mask=(chan < CW), other=0.0)[
                        None, :
                    ],
                )
        for r in tl.static_range(RED):
            gval = tl.load(f_off + r * CF, mask=em, other=0.0)
            if RANK == 1:
                gval = gval * cbv
            gy = gy + (gval,)

        # === Phase 1. Per degree: recompute rotation, kernel grads, gx, gD ===
        for l in tl.static_range(L + 1):
            base = l * l
            r0 = base + l

            xrows = ()
            for j in tl.static_range(2 * l + 1):
                xv = tl.load(
                    x_base + (base + j) * x_sd + chan_c[None, :],
                    mask=em,
                    other=0.0,
                )
                if HAS_DST:
                    xv += tl.load(
                        xd_base + (base + j) * xd_sd + chan_c[None, :],
                        mask=em,
                        other=0.0,
                    )
                xrows = xrows + (xv,)
            xl0 = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
            xlm = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
            xlp = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
            for j in tl.static_range(2 * l + 1):
                col = base + j
                xv = xrows[j]
                w0 = tl.load(
                    d_base + _rotation_entry_offset(r0, col, col, w_sr, w_sk, PACKED),
                    mask=e_mask,
                    other=0.0,
                )
                xl0 += w0[:, None] * xv
                if l >= 1:
                    wm = tl.load(
                        d_base
                        + _rotation_entry_offset(
                            r0 - 1, col, DIM + col - 1, w_sr, w_sk, PACKED
                        ),
                        mask=e_mask,
                        other=0.0,
                    )
                    wp = tl.load(
                        d_base
                        + _rotation_entry_offset(
                            r0 + 1, col, 2 * DIM + col - 2, w_sr, w_sk, PACKED
                        ),
                        mask=e_mask,
                        other=0.0,
                    )
                    xlm += wm[:, None] * xv
                    xlp += wp[:, None] * xv

            # Kernel gradient rows of input degree l.
            if RANK == 0:
                if l == 0:
                    t = gy[0] * xl0
                else:
                    t = gy[l] * xl0 + gy[NS0 + l - 1] * xlm + gy[NS0 + L + l - 1] * xlp
                tl.store(gkc_base + l * CW + chan[None, :], t, mask=em)
            elif RANK == 1:
                for o in tl.static_range(NS0):
                    tl.store(
                        gkc_base + l * NS0 + o,
                        tl.sum(gy[o] * xl0, axis=1),
                        mask=e_mask,
                    )
                if l >= 1:
                    for o in tl.static_range(L):
                        tl.store(
                            gkc_base + NS0 * NS0 + (l - 1) * L + o,
                            tl.sum(gy[NS0 + o] * xlm + gy[NS0 + L + o] * xlp, axis=1),
                            mask=e_mask,
                        )
            else:
                for o in tl.static_range(NS0):
                    t = gy[o] * xl0
                    for r in tl.static_range(RANK):
                        tl.store(
                            gkc_base + (l * NS0 + o) * RANK + r,
                            tl.sum(t * cbs[r], axis=1),
                            mask=e_mask,
                        )
                if l >= 1:
                    for o in tl.static_range(L):
                        t = gy[NS0 + o] * xlm + gy[NS0 + L + o] * xlp
                        for r in tl.static_range(RANK):
                            tl.store(
                                gkc_base + (NS0 * NS0 + (l - 1) * L + o) * RANK + r,
                                tl.sum(t * cbs[r], axis=1),
                                mask=e_mask,
                            )

            # Local-frame gradients of the reduced rows of degree l.
            g0 = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
            gm = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
            gp = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
            if RANK == 0:
                rad_l = tl.load(kc_base + l * CW + chan[None, :], mask=em, other=0.0)
                g0 = gy[l] * rad_l
                if l >= 1:
                    gm = gy[NS0 + l - 1] * rad_l
                    gp = gy[NS0 + L + l - 1] * rad_l
            elif RANK == 1:
                for o in tl.static_range(NS0):
                    k_val = tl.load(kc_base + l * NS0 + o, mask=e_mask, other=0.0)
                    g0 += k_val[:, None] * gy[o]
                if l >= 1:
                    for o in tl.static_range(L):
                        k_val = tl.load(
                            kc_base + NS0 * NS0 + (l - 1) * L + o,
                            mask=e_mask,
                            other=0.0,
                        )
                        gm += k_val[:, None] * gy[NS0 + o]
                        gp += k_val[:, None] * gy[NS0 + L + o]
            else:
                for o in tl.static_range(NS0):
                    keff = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
                    for r in tl.static_range(RANK):
                        keff += (
                            tl.load(
                                kc_base + (l * NS0 + o) * RANK + r,
                                mask=e_mask,
                                other=0.0,
                            )[:, None]
                            * cbs[r]
                        )
                    g0 += keff * gy[o]
                if l >= 1:
                    for o in tl.static_range(L):
                        keff = tl.zeros((BLOCK_E, BC), dtype=tl.float32)
                        for r in tl.static_range(RANK):
                            keff += (
                                tl.load(
                                    kc_base + (NS0 * NS0 + (l - 1) * L + o) * RANK + r,
                                    mask=e_mask,
                                    other=0.0,
                                )[:, None]
                                * cbs[r]
                            )
                        gm += keff * gy[NS0 + o]
                        gp += keff * gy[NS0 + L + o]

            # Rotation backward: node gradient rows and Wigner gradients.
            for j in tl.static_range(2 * l + 1):
                col = base + j
                xv = xrows[j]
                w0 = tl.load(
                    d_base + _rotation_entry_offset(r0, col, col, w_sr, w_sk, PACKED),
                    mask=e_mask,
                    other=0.0,
                )
                gx_row = w0[:, None] * g0
                tl.store(
                    gd_base
                    + _rotation_entry_offset(r0, col, col, gw_sr, gw_sk, PACKED),
                    tl.sum(g0 * xv, axis=1),
                    mask=e_mask,
                )
                if l >= 1:
                    wm = tl.load(
                        d_base
                        + _rotation_entry_offset(
                            r0 - 1, col, DIM + col - 1, w_sr, w_sk, PACKED
                        ),
                        mask=e_mask,
                        other=0.0,
                    )
                    wp = tl.load(
                        d_base
                        + _rotation_entry_offset(
                            r0 + 1, col, 2 * DIM + col - 2, w_sr, w_sk, PACKED
                        ),
                        mask=e_mask,
                        other=0.0,
                    )
                    gx_row += wm[:, None] * gm + wp[:, None] * gp
                    tl.store(
                        gd_base
                        + _rotation_entry_offset(
                            r0 - 1, col, DIM + col - 1, gw_sr, gw_sk, PACKED
                        ),
                        tl.sum(gm * xv, axis=1),
                        mask=e_mask,
                    )
                    tl.store(
                        gd_base
                        + _rotation_entry_offset(
                            r0 + 1, col, 2 * DIM + col - 2, gw_sr, gw_sk, PACKED
                        ),
                        tl.sum(gp * xv, axis=1),
                        mask=e_mask,
                    )
                tl.store(gxe_base + col * CW + chan[None, :], gx_row, mask=em)

    @triton.jit
    def _segment_sum_kernel(
        rows_ptr,  # (E, P) per-edge rows
        order_ptr,  # (E,) edge ids sorted by segment key
        row_ptr_ptr,  # (N + 1,) CSR offsets into ``order``
        out_ptr,  # (N, P)
        P: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Indirect CSR segment sum: ``out[n] = sum_{i in seg(n)} rows[order[i]]``.

        Each program owns one node and one contiguous range of columns.
        """
        node = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1)
        cols = chunk * BC + tl.arange(0, BC)
        col_mask = cols < P
        beg = tl.load(row_ptr_ptr + node).to(tl.int64)
        end = tl.load(row_ptr_ptr + node + 1).to(tl.int64)
        acc = tl.zeros((BC,), dtype=tl.float32)
        for i in range(beg, end):
            e = tl.load(order_ptr + i).to(tl.int64)
            acc += tl.load(rows_ptr + e * P + cols, mask=col_mask, other=0.0)
        tl.store(out_ptr + node * P + cols, acc, mask=col_mask)


def _segment_sum_impl(
    rows: Tensor, endpoint: Tensor, order: Tensor, row_ptr: Tensor
) -> Tensor:
    """Reduce messages in CSR order, retaining their endpoints for the adjoint."""
    n_seg = row_ptr.shape[0] - 1
    if not supports_tensor(rows):
        out = rows.new_zeros((n_seg, rows.shape[1], rows.shape[2]))
        return out.index_add_(0, endpoint, rows)
    out = torch.empty(
        (n_seg, rows.shape[1], rows.shape[2]), device=rows.device, dtype=rows.dtype
    )
    if has_no_edges(rows.shape[0]):
        return out.zero_()
    per_row = int(rows.shape[1]) * int(rows.shape[2])
    block = 256
    wrap_triton(_segment_sum_kernel)[(n_seg, triton.cdiv(per_row, block))](
        rows,
        order,
        row_ptr,
        out,
        P=per_row,
        BC=block,
        num_warps=4,
        num_stages=2,
    )
    return out


_segment_sum_op = torch.library.triton_op("sezm_triton::segment_sum", mutates_args=())(
    _segment_sum_impl
)


@_segment_sum_op.register_fake
def _(rows, endpoint, order, row_ptr):
    return rows.new_empty((row_ptr.shape[0] - 1, rows.shape[1], rows.shape[2]))


def _segment_setup_context(ctx, inputs, output):
    _, endpoint, _, _ = inputs
    ctx.save_for_backward(endpoint)


def _segment_sum_backward(ctx, grad_out):
    (endpoint,) = ctx.saved_tensors
    return grad_out.index_select(0, endpoint), None, None, None


_segment_sum_op.register_autograd(
    _segment_sum_backward, setup_context=_segment_setup_context
)
_segment_sum_op.register_autocast("cuda", torch.bfloat16)


def _rotate_mix_edge_reference(
    x: Tensor, src: Tensor, x_dst: Tensor | None, dst: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Node operand and gather index of the eager fallback.

    A two-source message is materialized as the per-edge sum
    ``x[src] + x_dst[dst]`` under the identity gather; a one-sided message
    keeps the node operand and the source index.
    """
    if x_dst is None:
        return x, src
    edge = torch.arange(src.shape[0], device=src.device, dtype=src.dtype)
    return x.index_select(0, src) + x_dst.index_select(0, dst), edge


def _destination_launch_args(
    x: Tensor, src: Tensor, x_dst: Tensor | None, dst: Tensor | None
) -> tuple:
    """Trailing destination arguments of the rotate-mix kernels.

    A one-sided launch passes its own operands as inert placeholders: the
    ``HAS_DST`` specialization never reads them.
    """
    if x_dst is None:
        return x, src, 0, 0
    return x_dst, dst, x_dst.stride(0), x_dst.stride(1)


def _projection_width(kc: Tensor, cb: Tensor, lmax: int, rank: int, c_wide: int) -> int:
    """Validate the uniform rank and return the compact per-edge stride."""
    if rank == 0:
        return 0
    width = compact_degree_kernel_size(lmax, 1) * rank
    if kc.shape[1] != width or cb.numel() != rank * c_wide:
        raise ValueError(
            f"Expected {width} degree columns and {rank * c_wide} basis elements, "
            f"got {kc.shape[1]} columns and {cb.numel()} elements"
        )
    return width


def _launch_rotate_mix(
    x: Tensor,
    src: Tensor,
    x_dst: Tensor | None,
    dst: Tensor | None,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
) -> Tensor:
    """Rotate and degree-mix every edge message in one launch, (F, E, ROW).

    The message is ``x[src[e]]``, or ``x[src[e]] + x_dst[dst[e]]`` for a
    two-source block; the kernel adds the two gathered rows in registers
    before the rotation.
    """
    if not supports_tensor(x):
        operand, index = _rotate_mix_edge_reference(x, src, x_dst, dst)
        return _rotate_mix_reference(
            operand, index, wigner, kc, cb, lmax, n_focus, rank
        )
    n_edge = src.shape[0]
    c_wide = int(x.shape[2])
    focus_dim = c_wide // int(n_focus)
    row = (3 * int(lmax) + 1) * focus_dim
    u = torch.empty(n_focus, n_edge, row, device=x.device, dtype=x.dtype)
    if has_no_edges(n_edge):
        return u
    xd, dd, xd_sn, xd_sd = _destination_launch_args(x, src, x_dst, dst)
    kcw = _projection_width(kc, cb, lmax, rank, c_wide)
    packed, w_se, w_sr, w_sk = wigner_strides(wigner)
    warps, stages = rotate_mix_fwd_config(c_wide, int(lmax))
    wrap_triton(_rotate_mix_fwd_kernel)[(n_edge,)](
        x,
        src,
        wigner,
        kc,
        cb,
        u,
        n_edge,
        x.stride(0),
        x.stride(1),
        w_se,
        w_sr,
        w_sk,
        L=int(lmax),
        CF=focus_dim,
        CW=c_wide,
        BC=triton.next_power_of_2(c_wide),
        RANK=int(rank),
        KCW=kcw,
        PACKED=packed,
        xd_ptr=xd,
        dst_ptr=dd,
        xd_sn=xd_sn,
        xd_sd=xd_sd,
        src_stride=src.stride(0),
        dst_stride=dd.stride(0),
        HAS_DST=x_dst is not None,
        num_warps=warps,
        num_stages=stages,
    )
    return u


def _launch_rotate_mix_bwd(
    grad_u: Tensor,
    x: Tensor,
    src: Tensor,
    x_dst: Tensor | None,
    dst: Tensor | None,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """One-launch backward: per-edge message gradient, Wigner and kernel grads.

    The per-edge rows are the cotangent of the gathered message; the caller
    reduces them onto the source nodes and, for a two-source block, onto the
    destination nodes as well.
    """
    if not supports_tensor(x):
        operand, index = _rotate_mix_edge_reference(x, src, x_dst, dst)
        return _rotate_mix_backward_reference(
            grad_u, operand, index, wigner, kc, cb, lmax, n_focus, rank
        )
    n_edge = src.shape[0]
    c_wide = int(x.shape[2])
    dim = (int(lmax) + 1) ** 2
    grad_x_edge = torch.empty(n_edge, dim, c_wide, device=x.device, dtype=x.dtype)
    grad_wigner = wigner.new_zeros(wigner.shape)
    grad_kc = kc.new_empty(kc.shape)
    if has_no_edges(n_edge):
        return grad_x_edge, grad_wigner, grad_kc
    xd, dd, xd_sn, xd_sd = _destination_launch_args(x, src, x_dst, dst)
    # The edge-block schedule engages on swept-and-winning keys. The shape
    # key ``(C_wide, lmax)`` covers every mixer rank up to
    # ``ROTATE_MIX_BWD_BLOCK_MAX_RANK``; a wider mixer is looked up under its
    # own rank-bearing key and keeps the per-edge kernel without one, because
    # its reduction count per slot and its register footprint differ from the
    # narrow mixers the shape key was swept at. The branch resolves at trace
    # time, so exactly one kernel reaches the compiled graph.
    block_cfg = rotate_mix_bwd_block_config(c_wide, int(lmax), int(rank))
    packed, w_se, w_sr, w_sk = wigner_strides(wigner)
    _, gw_se, gw_sr, gw_sk = wigner_strides(grad_wigner)
    kcw = _projection_width(kc, cb, lmax, rank, c_wide)
    if block_cfg is None:
        warps, stages = _ROTATE_MIX_BWD_CONFIG
        launch = wrap_triton(_rotate_mix_bwd_kernel)[(n_edge,)]
        extra = {}
    else:
        block_e, warps, stages = block_cfg
        launch = wrap_triton(_rotate_mix_bwd_block_kernel)[
            (triton.cdiv(n_edge, block_e),)
        ]
        extra = {"BLOCK_E": block_e}
    launch(
        grad_u,
        x,
        src,
        wigner,
        kc,
        cb,
        grad_x_edge,
        grad_wigner,
        grad_kc,
        n_edge,
        x.stride(0),
        x.stride(1),
        w_se,
        w_sr,
        w_sk,
        gw_se,
        gw_sr,
        gw_sk,
        L=int(lmax),
        CF=c_wide // int(n_focus),
        CW=c_wide,
        BC=triton.next_power_of_2(c_wide),
        RANK=int(rank),
        KCW=kcw,
        PACKED=packed,
        xd_ptr=xd,
        dst_ptr=dd,
        xd_sn=xd_sn,
        xd_sd=xd_sd,
        src_stride=src.stride(0),
        dst_stride=dd.stride(0),
        HAS_DST=x_dst is not None,
        num_warps=warps,
        num_stages=stages,
        **extra,
    )
    return grad_x_edge, grad_wigner, grad_kc


def _rotate_mix_impl(
    x: Tensor,
    src: Tensor,
    src_order: Tensor,
    src_rowptr: Tensor,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
    x_dst: Tensor | None = None,
    dst: Tensor | None = None,
    dst_order: Tensor | None = None,
    dst_rowptr: Tensor | None = None,
) -> Tensor:
    # The backward reduces the gathered message over each active endpoint.
    del src_order, src_rowptr, dst_order, dst_rowptr
    return _launch_rotate_mix(x, src, x_dst, dst, wigner, kc, cb, lmax, n_focus, rank)


def _rotate_mix_bwd_impl(
    grad_u: Tensor,
    x: Tensor,
    src: Tensor,
    src_order: Tensor,
    src_rowptr: Tensor,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
    x_dst: Tensor | None = None,
    dst: Tensor | None = None,
    dst_order: Tensor | None = None,
    dst_rowptr: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    # Force training applies the endpoint reductions again at second order.
    del src_order, src_rowptr, dst_order, dst_rowptr
    return _launch_rotate_mix_bwd(
        grad_u, x, src, x_dst, dst, wigner, kc, cb, lmax, n_focus, rank
    )


_rotate_mix_op = torch.library.triton_op(
    "sezm_triton::so2_rotate_mix", mutates_args=()
)(_rotate_mix_impl)
_rotate_mix_bwd_op = torch.library.triton_op(
    "sezm_triton::so2_rotate_mix_bwd", mutates_args=()
)(_rotate_mix_bwd_impl)


@_rotate_mix_op.register_fake
def _(
    x,
    src,
    src_order,
    src_rowptr,
    wigner,
    kc,
    cb,
    lmax,
    n_focus,
    rank,
    x_dst=None,
    dst=None,
    dst_order=None,
    dst_rowptr=None,
):
    focus_dim = x.shape[2] // n_focus
    return x.new_empty((n_focus, src.shape[0], (3 * lmax + 1) * focus_dim))


@_rotate_mix_bwd_op.register_fake
def _(
    grad_u,
    x,
    src,
    src_order,
    src_rowptr,
    wigner,
    kc,
    cb,
    lmax,
    n_focus,
    rank,
    x_dst=None,
    dst=None,
    dst_order=None,
    dst_rowptr=None,
):
    return (
        x.new_empty((src.shape[0], (lmax + 1) ** 2, x.shape[2])),
        wigner.new_empty(wigner.shape),
        kc.new_empty(kc.shape),
    )


def rotate_mix_basis_grad(
    grad_u: Tensor,
    x: Tensor,
    src: Tensor,
    wigner: Tensor,
    kc: Tensor,
    cb: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
    x_dst: Tensor | None = None,
    dst: Tensor | None = None,
) -> Tensor:
    """Contract the degree kernel and the rotated feature against the cotangent.

    The operator is linear in the channel basis, so its gradient
    ``sum_{e,i,o} K[e,i,o,r] x_local[e,i,c] g[e,o,c]`` does not involve ``cb``.
    The rotated feature is recomputed with rotate_to_local_block so no
    extra activation needs to cross the autograd boundary.

    Parameters
    ----------
    grad_u : Tensor
        Upstream gradient in the focus-major layout ``(F, E, ROW)``.
    x : Tensor
        Node features with shape ``(N, D, C_wide)``.
    src : Tensor
        Source node index of each edge, with shape ``(E,)``.
    wigner : Tensor
        Dense (E, D, D) Wigner matrices or packed (E, 3 * D - 2) runs.
    kc : Tensor
        Projected degree kernel, flattened per edge.
    cb : Tensor
        Per-rank channel basis with shape (R, C_wide) or flattened.
    lmax : int
        Maximum degree.
    n_focus : int
        Number of focus streams.
    rank : int
        Channel-basis rank; the mixer is basis-free when zero.
    x_dst : Tensor, optional
        Destination operand of a two-source message, with shape
        ``(N, D, C_wide)``; its rotated rows add to the source rows.
    dst : Tensor, optional
        Destination node index of each edge, with shape ``(E,)``.

    Returns
    -------
    Tensor
        Gradient of the channel basis, shaped like ``cb``.
    """
    if wigner.dim() == 2:
        wigner = packed_to_dense(wigner, int(lmax))
    x_local = rotate_to_local_block(x, src, wigner, int(lmax))  # (E, reduced, C_wide)
    if x_dst is not None:
        x_local = x_local + rotate_to_local_block(x_dst, dst, wigner, int(lmax))
    n_edge, reduced, c_wide = x_local.shape
    focus_dim = c_wide // int(n_focus)
    grad_y = (
        grad_u.view(int(n_focus), n_edge, reduced, focus_dim)
        .permute(1, 2, 0, 3)
        .reshape(n_edge, reduced, c_wide)
    )
    kernel = kc.view(n_edge, compact_degree_kernel_size(lmax, 1), int(rank))
    return channel_basis_grad(grad_y, kernel, x_local, lmax).to(cb.dtype).view_as(cb)


def _rotate_mix_setup_context(ctx, inputs, output):
    ctx.lmax, ctx.n_focus, ctx.rank = inputs[7:10]
    ctx.save_for_backward(*inputs[:7], *inputs[10:])


def _rotate_mix_backward(ctx, grad_u):
    """Reduce the per-edge message gradient onto each trainable endpoint."""
    x, src, order, rowptr, wigner, kc, cb, x_dst, dst, dst_order, dst_rowptr = (
        ctx.saved_tensors
    )
    grad_u = grad_u.contiguous()
    operands = (wigner, kc, cb, ctx.lmax, ctx.n_focus, ctx.rank)
    needs = ctx.needs_input_grad
    grad_edge, grad_wigner, grad_kc = _rotate_mix_bwd_op(
        grad_u, x, src, order, rowptr, *operands, x_dst, dst, dst_order, dst_rowptr
    )
    grad_x = _segment_sum_op(grad_edge, src, order, rowptr) if needs[0] else None
    grad_dst = (
        _segment_sum_op(grad_edge, dst, dst_order, dst_rowptr)
        if x_dst is not None and needs[10]
        else None
    )
    grad_cb = (
        rotate_mix_basis_grad(grad_u, x, src, *operands, x_dst=x_dst, dst=dst)
        if ctx.rank > 0 and needs[6]
        else None
    )
    return (
        grad_x,
        None,
        None,
        None,
        grad_wigner,
        grad_kc,
        grad_cb,
        None,
        None,
        None,
        grad_dst,
        None,
        None,
        None,
    )


def _rotate_mix_bwd_setup_context(ctx, inputs, output):
    ctx.lmax, ctx.n_focus, ctx.rank = inputs[8:11]
    ctx.save_for_backward(*inputs[:8], *inputs[11:])
    ctx.set_materialize_grads(False)


def _rotate_mix_bwd_backward(ctx, h_x, h_wigner, h_kc):
    """Differentiate the message, Wigner and degree-kernel gradients.

    The message cotangent already belongs to edges, so it enters with an
    identity gather. The other substitutions retain the original endpoints
    and their stable reduction order.
    """
    grad_u, x, src, order, rowptr, wigner, kc, cb, x_dst, dst, dst_order, dst_rowptr = (
        ctx.saved_tensors
    )
    needs = ctx.needs_input_grad
    grad_grad_u = grad_edge = grad_wigner = grad_kc = grad_cb = None
    for replaced, features, matrix, kernel in trilinear_substitutions(
        x, wigner, kc, h_x, h_wigner, h_kc
    ):
        if replaced == 0:
            offsets = torch.arange(
                src.shape[0] + 1, device=src.device, dtype=torch.int64
            )
            index = offsets[:-1]
            source = (features.contiguous(), index, index, offsets)
            destination = (None, None, None, None)
        else:
            source = (features, src, order, rowptr)
            destination = (x_dst, dst, dst_order, dst_rowptr)
        operands = (matrix, kernel.contiguous(), cb, ctx.lmax, ctx.n_focus, ctx.rank)
        if needs[0]:
            term = _rotate_mix_op(*source, *operands, *destination)
            grad_grad_u = accumulate(grad_grad_u, term)
        terms = _rotate_mix_bwd_op(grad_u, *source, *operands, *destination)
        if replaced != 0:
            grad_edge = accumulate(grad_edge, terms[0])
        if replaced != 1:
            grad_wigner = accumulate(grad_wigner, terms[1])
        if replaced != 2:
            grad_kc = accumulate(grad_kc, terms[2])
        if ctx.rank > 0 and needs[7]:
            basis = rotate_mix_basis_grad(
                grad_u, *source[:2], *operands, *destination[:2]
            )
            grad_cb = accumulate(grad_cb, basis)

    grad_x = grad_dst = None
    if grad_edge is not None:
        if needs[1]:
            grad_x = _segment_sum_op(grad_edge, src, order, rowptr)
        if x_dst is not None and needs[11]:
            grad_dst = _segment_sum_op(grad_edge, dst, dst_order, dst_rowptr)
    return (
        grad_grad_u,
        grad_x,
        None,
        None,
        None,
        grad_wigner,
        grad_kc,
        grad_cb,
        None,
        None,
        None,
        grad_dst,
        None,
        None,
        None,
    )


_rotate_mix_op.register_autograd(
    _rotate_mix_backward, setup_context=_rotate_mix_setup_context
)
_rotate_mix_bwd_op.register_autograd(
    _rotate_mix_bwd_backward, setup_context=_rotate_mix_bwd_setup_context
)
_rotate_mix_op.register_autocast("cuda", torch.bfloat16)


def _rotate_mix_message(
    conv: SO2Convolution,
    x: Tensor,
    edge_cache: EdgeCache,
    kc: Tensor,
    cb: Tensor,
    rank: int,
) -> Tensor:
    """Rotate and degree-mix each edge's source and optional destination row."""
    destination = destination_operand(conv, edge_cache)
    extra = ()
    if destination is not None:
        extra = (
            destination.contiguous(),
            edge_cache.dst,
            *cached_edge_csr(edge_cache, "dst", destination.shape[0]),
        )
    return _rotate_mix_op(
        x.contiguous(),
        edge_cache.src,
        *cached_edge_csr(edge_cache, "src", x.shape[0]),
        value_wigner_operand(conv, edge_cache),
        kc.contiguous(),
        cb.contiguous(),
        conv.lmax,
        conv.n_focus,
        rank,
        *extra,
    )
