# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: ANN001, ANN202
"""Training derivatives of the bilinear grid pair product.

One program per pair and channel block walks the grid in tiles.
For fixed synthesis and analysis matrices T and F, the pair product
is F^T[(T left) (T right)]. Each input gradient is bilinear in the
output cotangent go and the opposite input. The three second-order
terms share one grid traversal.

    ggo  = F^T[(T h_gl) (T r)] + F^T[(T l) (T h_gr)]
    g2_l = T^T[(F go) (T h_gr)]
    g2_r = T^T[(F go) (T h_gl)]

The projection matrices are fixed. CUDA autocast supplies bfloat16
operands. Float32 products use IEEE precision. Both paths accumulate
in float32. Inversion-symmetric projections separate even and odd slots.
"""

from __future__ import (
    annotations,
)

from functools import (
    lru_cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch import (
    Tensor,
)
from torch.fx.experimental.symbolic_shapes import (
    guard_int,
)
from torch.library import (
    wrap_triton,
)

from deepmd.execution.kernels.device.nv.launch.tables import (
    device_table,
)
from deepmd.execution.kernels.device.nv.launch.triton_config_data import (
    GRID_PAIR_CONFIGS,
)
from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
    supports_tensor,
    tile_width,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)

_Shape = tuple[int | torch.SymInt, ...]
_ShapeKey = tuple[str, int, int, int, int, bool, int, torch.dtype]
_LaunchConfig = tuple[int, int, int]

if TYPE_CHECKING:
    from triton.runtime.jit import (
        JITFunction,
    )

__all__ = [
    "grid_pair_train",
]


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _slots(
        order_ptr,
        START: tl.constexpr,
        STOP: tl.constexpr,
        WIDTH: tl.constexpr,
        EVEN_COUNT: tl.constexpr,
    ):
        """Select a coefficient tile or a parity-ordered range of slots."""
        slot = START + tl.arange(0, WIDTH)
        valid = slot < STOP
        if EVEN_COUNT:
            slot = tl.load(order_ptr + slot, mask=valid, other=0)
        return slot, valid

    @triton.jit
    def _projection_offsets(grid, grid_mask, slot, valid, P_DIM: tl.constexpr):
        return grid[:, None] * P_DIM + slot[None, :], grid_mask[:, None] & valid[
            None, :
        ]

    @triton.jit
    def _coeff_offsets(
        pair,
        slot,
        channel,
        stride_batch,
        stride_coeff,
        stride_focus,
        stride_channel,
        PACKED: tl.constexpr,
        N_FOCUS: tl.constexpr,
        N_FRAMES: tl.constexpr,
        C_ALL: tl.constexpr,
    ):
        """Map a packed ``(pair, slot, channel)`` tile onto an NDFC tensor."""
        # A degree-major view can span more than 2**31 elements with
        # individual strides that still fit in signed 32-bit integers.
        slot = slot.to(tl.int64)
        channel = channel.to(tl.int64)
        if PACKED:
            return (
                pair * stride_batch
                + slot[:, None] * stride_coeff
                + channel[None, :] * stride_channel
            )
        batch = pair // N_FOCUS
        focus = pair % N_FOCUS
        degree = slot // N_FRAMES
        frame = slot % N_FRAMES
        packed_channel = frame[:, None] * C_ALL + channel[None, :]
        return (
            batch * stride_batch
            + degree[:, None] * stride_coeff
            + focus * stride_focus
            + packed_channel * stride_channel
        )

    @triton.jit
    def _grid_pair_fwd_kernel(
        left_ptr,
        right_ptr,
        tg_ptr,
        fg_ptr,
        order_ptr,
        out_ptr,
        left_s0,
        left_s1,
        left_s2,
        left_s3,
        right_s0,
        right_s1,
        right_s2,
        right_s3,
        out_s0,
        out_s1,
        out_s2,
        out_s3,
        n_grid,
        PACKED: tl.constexpr,
        N_FOCUS: tl.constexpr,
        N_FRAMES: tl.constexpr,
        P_DIM: tl.constexpr,
        P_HI: tl.constexpr,
        P_LO: tl.constexpr,
        C_ALL: tl.constexpr,
        C_BLK: tl.constexpr,
        BLOCK_G: tl.constexpr,
        EVEN_COUNT: tl.constexpr = 0,
    ):
        """Evaluate ``out = F^T[(T l) (T r)]``, one output tile per program.

        The slot axis is covered by a power-of-two high segment and an
        optional low segment for the remainder, e.g. 75 slots use 64 + 16. With
        parity ordering the segments cover even and odd slots separately.
        """
        pair = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        c_idx = cb * C_BLK + tl.arange(0, C_BLK)
        c_mask = c_idx < C_ALL

        p_hi, hi_mask = _slots(
            order_ptr, 0, EVEN_COUNT if EVEN_COUNT else P_DIM, P_HI, EVEN_COUNT
        )
        left_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            left_s0,
            left_s1,
            left_s2,
            left_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        right_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            right_s0,
            right_s1,
            right_s2,
            right_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        out_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            out_s0,
            out_s1,
            out_s2,
            out_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        m_hi = hi_mask[:, None] & c_mask[None, :]
        lv_hi = tl.load(left_ptr + left_hi, mask=m_hi, other=0.0)
        rv_hi = tl.load(right_ptr + right_hi, mask=m_hi, other=0.0)
        acc_hi = tl.zeros((P_HI, C_BLK), dtype=tl.float32)
        if P_LO > 0:
            p_lo, lo_mask = _slots(
                order_ptr, EVEN_COUNT if EVEN_COUNT else P_HI, P_DIM, P_LO, EVEN_COUNT
            )
            left_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                left_s0,
                left_s1,
                left_s2,
                left_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            right_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                right_s0,
                right_s1,
                right_s2,
                right_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            out_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                out_s0,
                out_s1,
                out_s2,
                out_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            m_lo = lo_mask[:, None] & c_mask[None, :]
            lv_lo = tl.load(left_ptr + left_lo, mask=m_lo, other=0.0)
            rv_lo = tl.load(right_ptr + right_lo, mask=m_lo, other=0.0)
            acc_lo = tl.zeros((P_LO, C_BLK), dtype=tl.float32)

        for g0 in range(0, n_grid, BLOCK_G):
            g_idx = g0 + tl.arange(0, BLOCK_G)
            g_mask = g_idx < n_grid
            prj_hi, pm_hi = _projection_offsets(g_idx, g_mask, p_hi, hi_mask, P_DIM)
            tg_hi = tl.load(tg_ptr + prj_hi, mask=pm_hi, other=0.0)
            lg = tl.dot(tg_hi, lv_hi, input_precision="ieee")
            rg = tl.dot(tg_hi, rv_hi, input_precision="ieee")
            if P_LO > 0:
                prj_lo, pm_lo = _projection_offsets(g_idx, g_mask, p_lo, lo_mask, P_DIM)
                tg_lo = tl.load(tg_ptr + prj_lo, mask=pm_lo, other=0.0)
                if EVEN_COUNT:
                    lg_odd = tl.dot(tg_lo, lv_lo, input_precision="ieee")
                else:
                    lg += tl.dot(tg_lo, lv_lo, input_precision="ieee")
                if EVEN_COUNT:
                    rg_odd = tl.dot(tg_lo, rv_lo, input_precision="ieee")
                else:
                    rg += tl.dot(tg_lo, rv_lo, input_precision="ieee")
            fg_hi = tl.load(fg_ptr + prj_hi, mask=pm_hi, other=0.0)
            if EVEN_COUNT:
                prod = (lg * rg + lg_odd * rg_odd).to(fg_hi.dtype)
                prod_odd = (lg * rg_odd + lg_odd * rg).to(fg_hi.dtype)
            else:
                prod = (lg * rg).to(fg_hi.dtype)
            acc_hi += tl.dot(tl.trans(fg_hi), prod, input_precision="ieee")
            if P_LO > 0:
                fg_lo = tl.load(fg_ptr + prj_lo, mask=pm_lo, other=0.0)
                acc_lo += tl.dot(
                    tl.trans(fg_lo),
                    prod_odd if EVEN_COUNT else prod,
                    input_precision="ieee",
                )

        tl.store(out_ptr + out_hi, acc_hi.to(out_ptr.dtype.element_ty), mask=m_hi)
        if P_LO > 0:
            tl.store(out_ptr + out_lo, acc_lo.to(out_ptr.dtype.element_ty), mask=m_lo)

    @triton.jit
    def _grid_pair_bwd_kernel(
        go_ptr,
        left_ptr,
        right_ptr,
        tg_ptr,
        fg_ptr,
        order_ptr,
        gl_ptr,
        gr_ptr,
        go_s0,
        go_s1,
        go_s2,
        go_s3,
        left_s0,
        left_s1,
        left_s2,
        left_s3,
        right_s0,
        right_s1,
        right_s2,
        right_s3,
        gl_s0,
        gl_s1,
        gl_s2,
        gl_s3,
        gr_s0,
        gr_s1,
        gr_s2,
        gr_s3,
        n_grid,
        PACKED: tl.constexpr,
        N_FOCUS: tl.constexpr,
        N_FRAMES: tl.constexpr,
        P_DIM: tl.constexpr,
        P_HI: tl.constexpr,
        P_LO: tl.constexpr,
        C_ALL: tl.constexpr,
        C_BLK: tl.constexpr,
        BLOCK_G: tl.constexpr,
        EVEN_COUNT: tl.constexpr = 0,
    ):
        """g_l = T^T[(F go)(T r)], g_r = T^T[(F go)(T l)], one shared walk."""
        pair = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        c_idx = cb * C_BLK + tl.arange(0, C_BLK)
        c_mask = c_idx < C_ALL

        p_hi, hi_mask = _slots(
            order_ptr, 0, EVEN_COUNT if EVEN_COUNT else P_DIM, P_HI, EVEN_COUNT
        )
        go_hi_offset = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            go_s0,
            go_s1,
            go_s2,
            go_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        left_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            left_s0,
            left_s1,
            left_s2,
            left_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        right_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            right_s0,
            right_s1,
            right_s2,
            right_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        gl_hi_offset = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            gl_s0,
            gl_s1,
            gl_s2,
            gl_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        gr_hi_offset = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            gr_s0,
            gr_s1,
            gr_s2,
            gr_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        m_hi = hi_mask[:, None] & c_mask[None, :]
        lv_hi = tl.load(left_ptr + left_hi, mask=m_hi, other=0.0)
        rv_hi = tl.load(right_ptr + right_hi, mask=m_hi, other=0.0)
        go_hi = tl.load(go_ptr + go_hi_offset, mask=m_hi, other=0.0)
        gl_hi = tl.zeros((P_HI, C_BLK), dtype=tl.float32)
        gr_hi = tl.zeros((P_HI, C_BLK), dtype=tl.float32)
        if P_LO > 0:
            p_lo, lo_mask = _slots(
                order_ptr, EVEN_COUNT if EVEN_COUNT else P_HI, P_DIM, P_LO, EVEN_COUNT
            )
            go_lo_offset = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                go_s0,
                go_s1,
                go_s2,
                go_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            left_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                left_s0,
                left_s1,
                left_s2,
                left_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            right_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                right_s0,
                right_s1,
                right_s2,
                right_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            gl_lo_offset = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                gl_s0,
                gl_s1,
                gl_s2,
                gl_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            gr_lo_offset = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                gr_s0,
                gr_s1,
                gr_s2,
                gr_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            m_lo = lo_mask[:, None] & c_mask[None, :]
            lv_lo = tl.load(left_ptr + left_lo, mask=m_lo, other=0.0)
            rv_lo = tl.load(right_ptr + right_lo, mask=m_lo, other=0.0)
            go_lo = tl.load(go_ptr + go_lo_offset, mask=m_lo, other=0.0)
            gl_lo = tl.zeros((P_LO, C_BLK), dtype=tl.float32)
            gr_lo = tl.zeros((P_LO, C_BLK), dtype=tl.float32)

        for g0 in range(0, n_grid, BLOCK_G):
            g_idx = g0 + tl.arange(0, BLOCK_G)
            g_mask = g_idx < n_grid
            prj_hi, pm_hi = _projection_offsets(g_idx, g_mask, p_hi, hi_mask, P_DIM)
            tg_hi = tl.load(tg_ptr + prj_hi, mask=pm_hi, other=0.0)
            fg_hi = tl.load(fg_ptr + prj_hi, mask=pm_hi, other=0.0)
            lg = tl.dot(tg_hi, lv_hi, input_precision="ieee")
            rg = tl.dot(tg_hi, rv_hi, input_precision="ieee")
            gv = tl.dot(fg_hi, go_hi, input_precision="ieee")
            if P_LO > 0:
                prj_lo, pm_lo = _projection_offsets(g_idx, g_mask, p_lo, lo_mask, P_DIM)
                tg_lo = tl.load(tg_ptr + prj_lo, mask=pm_lo, other=0.0)
                fg_lo = tl.load(fg_ptr + prj_lo, mask=pm_lo, other=0.0)
                if EVEN_COUNT:
                    lg_odd = tl.dot(tg_lo, lv_lo, input_precision="ieee")
                else:
                    lg += tl.dot(tg_lo, lv_lo, input_precision="ieee")
                if EVEN_COUNT:
                    rg_odd = tl.dot(tg_lo, rv_lo, input_precision="ieee")
                else:
                    rg += tl.dot(tg_lo, rv_lo, input_precision="ieee")
                if EVEN_COUNT:
                    gv_odd = tl.dot(fg_lo, go_lo, input_precision="ieee")
                else:
                    gv += tl.dot(fg_lo, go_lo, input_precision="ieee")
            if EVEN_COUNT:
                wl = (gv * rg + gv_odd * rg_odd).to(tg_hi.dtype)
                wr = (gv * lg + gv_odd * lg_odd).to(tg_hi.dtype)
                wl_odd = (gv * rg_odd + gv_odd * rg).to(tg_hi.dtype)
                wr_odd = (gv * lg_odd + gv_odd * lg).to(tg_hi.dtype)
            else:
                wl = (gv * rg).to(tg_hi.dtype)
                wr = (gv * lg).to(tg_hi.dtype)
            tgt_hi = tl.trans(tg_hi)
            gl_hi += tl.dot(tgt_hi, wl, input_precision="ieee")
            gr_hi += tl.dot(tgt_hi, wr, input_precision="ieee")
            if P_LO > 0:
                tgt_lo = tl.trans(tg_lo)
                gl_lo += tl.dot(
                    tgt_lo, wl_odd if EVEN_COUNT else wl, input_precision="ieee"
                )
                gr_lo += tl.dot(
                    tgt_lo, wr_odd if EVEN_COUNT else wr, input_precision="ieee"
                )

        tl.store(gl_ptr + gl_hi_offset, gl_hi.to(gl_ptr.dtype.element_ty), mask=m_hi)
        tl.store(gr_ptr + gr_hi_offset, gr_hi.to(gr_ptr.dtype.element_ty), mask=m_hi)
        if P_LO > 0:
            tl.store(
                gl_ptr + gl_lo_offset, gl_lo.to(gl_ptr.dtype.element_ty), mask=m_lo
            )
            tl.store(
                gr_ptr + gr_lo_offset, gr_lo.to(gr_ptr.dtype.element_ty), mask=m_lo
            )

    @triton.jit
    def _grid_pair_bwd2_kernel(
        hgl_ptr,
        hgr_ptr,
        go_ptr,
        left_ptr,
        right_ptr,
        tg_ptr,
        fg_ptr,
        order_ptr,
        ggo_ptr,
        g2l_ptr,
        g2r_ptr,
        hgl_s0,
        hgl_s1,
        hgl_s2,
        hgl_s3,
        hgr_s0,
        hgr_s1,
        hgr_s2,
        hgr_s3,
        go_s0,
        go_s1,
        go_s2,
        go_s3,
        left_s0,
        left_s1,
        left_s2,
        left_s3,
        right_s0,
        right_s1,
        right_s2,
        right_s3,
        ggo_s0,
        ggo_s1,
        ggo_s2,
        ggo_s3,
        g2l_s0,
        g2l_s1,
        g2l_s2,
        g2l_s3,
        g2r_s0,
        g2r_s1,
        g2r_s2,
        g2r_s3,
        n_grid,
        PACKED: tl.constexpr,
        N_FOCUS: tl.constexpr,
        N_FRAMES: tl.constexpr,
        P_DIM: tl.constexpr,
        P_HI: tl.constexpr,
        P_LO: tl.constexpr,
        C_ALL: tl.constexpr,
        C_BLK: tl.constexpr,
        BLOCK_G: tl.constexpr,
        EVEN_COUNT: tl.constexpr = 0,
    ):
        """Force-regime curvature: three outputs off one grid walk."""
        pair = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        c_idx = cb * C_BLK + tl.arange(0, C_BLK)
        c_mask = c_idx < C_ALL

        p_hi, hi_mask = _slots(
            order_ptr, 0, EVEN_COUNT if EVEN_COUNT else P_DIM, P_HI, EVEN_COUNT
        )
        hgl_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            hgl_s0,
            hgl_s1,
            hgl_s2,
            hgl_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        hgr_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            hgr_s0,
            hgr_s1,
            hgr_s2,
            hgr_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        go_hi_offset = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            go_s0,
            go_s1,
            go_s2,
            go_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        left_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            left_s0,
            left_s1,
            left_s2,
            left_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        right_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            right_s0,
            right_s1,
            right_s2,
            right_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        ggo_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            ggo_s0,
            ggo_s1,
            ggo_s2,
            ggo_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        g2l_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            g2l_s0,
            g2l_s1,
            g2l_s2,
            g2l_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        g2r_hi = _coeff_offsets(
            pair,
            p_hi,
            c_idx,
            g2r_s0,
            g2r_s1,
            g2r_s2,
            g2r_s3,
            PACKED,
            N_FOCUS,
            N_FRAMES,
            C_ALL,
        )
        m_hi = hi_mask[:, None] & c_mask[None, :]
        lv_hi = tl.load(left_ptr + left_hi, mask=m_hi, other=0.0)
        rv_hi = tl.load(right_ptr + right_hi, mask=m_hi, other=0.0)
        go_hi = tl.load(go_ptr + go_hi_offset, mask=m_hi, other=0.0)
        hl_hi = tl.load(hgl_ptr + hgl_hi, mask=m_hi, other=0.0)
        hr_hi = tl.load(hgr_ptr + hgr_hi, mask=m_hi, other=0.0)
        ao_hi = tl.zeros((P_HI, C_BLK), dtype=tl.float32)
        al_hi = tl.zeros((P_HI, C_BLK), dtype=tl.float32)
        ar_hi = tl.zeros((P_HI, C_BLK), dtype=tl.float32)
        if P_LO > 0:
            p_lo, lo_mask = _slots(
                order_ptr, EVEN_COUNT if EVEN_COUNT else P_HI, P_DIM, P_LO, EVEN_COUNT
            )
            hgl_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                hgl_s0,
                hgl_s1,
                hgl_s2,
                hgl_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            hgr_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                hgr_s0,
                hgr_s1,
                hgr_s2,
                hgr_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            go_lo_offset = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                go_s0,
                go_s1,
                go_s2,
                go_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            left_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                left_s0,
                left_s1,
                left_s2,
                left_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            right_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                right_s0,
                right_s1,
                right_s2,
                right_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            ggo_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                ggo_s0,
                ggo_s1,
                ggo_s2,
                ggo_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            g2l_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                g2l_s0,
                g2l_s1,
                g2l_s2,
                g2l_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            g2r_lo = _coeff_offsets(
                pair,
                p_lo,
                c_idx,
                g2r_s0,
                g2r_s1,
                g2r_s2,
                g2r_s3,
                PACKED,
                N_FOCUS,
                N_FRAMES,
                C_ALL,
            )
            m_lo = lo_mask[:, None] & c_mask[None, :]
            lv_lo = tl.load(left_ptr + left_lo, mask=m_lo, other=0.0)
            rv_lo = tl.load(right_ptr + right_lo, mask=m_lo, other=0.0)
            go_lo = tl.load(go_ptr + go_lo_offset, mask=m_lo, other=0.0)
            hl_lo = tl.load(hgl_ptr + hgl_lo, mask=m_lo, other=0.0)
            hr_lo = tl.load(hgr_ptr + hgr_lo, mask=m_lo, other=0.0)
            ao_lo = tl.zeros((P_LO, C_BLK), dtype=tl.float32)
            al_lo = tl.zeros((P_LO, C_BLK), dtype=tl.float32)
            ar_lo = tl.zeros((P_LO, C_BLK), dtype=tl.float32)

        for g0 in range(0, n_grid, BLOCK_G):
            g_idx = g0 + tl.arange(0, BLOCK_G)
            g_mask = g_idx < n_grid
            prj_hi, pm_hi = _projection_offsets(g_idx, g_mask, p_hi, hi_mask, P_DIM)
            tg_hi = tl.load(tg_ptr + prj_hi, mask=pm_hi, other=0.0)
            fg_hi = tl.load(fg_ptr + prj_hi, mask=pm_hi, other=0.0)
            lg = tl.dot(tg_hi, lv_hi, input_precision="ieee")
            rg = tl.dot(tg_hi, rv_hi, input_precision="ieee")
            gv = tl.dot(fg_hi, go_hi, input_precision="ieee")
            hlg = tl.dot(tg_hi, hl_hi, input_precision="ieee")
            hrg = tl.dot(tg_hi, hr_hi, input_precision="ieee")
            if P_LO > 0:
                prj_lo, pm_lo = _projection_offsets(g_idx, g_mask, p_lo, lo_mask, P_DIM)
                tg_lo = tl.load(tg_ptr + prj_lo, mask=pm_lo, other=0.0)
                fg_lo = tl.load(fg_ptr + prj_lo, mask=pm_lo, other=0.0)
                if EVEN_COUNT:
                    lg_odd = tl.dot(tg_lo, lv_lo, input_precision="ieee")
                else:
                    lg += tl.dot(tg_lo, lv_lo, input_precision="ieee")
                if EVEN_COUNT:
                    rg_odd = tl.dot(tg_lo, rv_lo, input_precision="ieee")
                else:
                    rg += tl.dot(tg_lo, rv_lo, input_precision="ieee")
                if EVEN_COUNT:
                    gv_odd = tl.dot(fg_lo, go_lo, input_precision="ieee")
                else:
                    gv += tl.dot(fg_lo, go_lo, input_precision="ieee")
                if EVEN_COUNT:
                    hlg_odd = tl.dot(tg_lo, hl_lo, input_precision="ieee")
                else:
                    hlg += tl.dot(tg_lo, hl_lo, input_precision="ieee")
                if EVEN_COUNT:
                    hrg_odd = tl.dot(tg_lo, hr_lo, input_precision="ieee")
                else:
                    hrg += tl.dot(tg_lo, hr_lo, input_precision="ieee")
            if EVEN_COUNT:
                wo = (hlg * rg + hlg_odd * rg_odd + lg * hrg + lg_odd * hrg_odd).to(
                    fg_hi.dtype
                )
                wl = (gv * hrg + gv_odd * hrg_odd).to(tg_hi.dtype)
                wr = (gv * hlg + gv_odd * hlg_odd).to(tg_hi.dtype)
                wo_odd = (hlg * rg_odd + hlg_odd * rg + lg * hrg_odd + lg_odd * hrg).to(
                    fg_hi.dtype
                )
                wl_odd = (gv * hrg_odd + gv_odd * hrg).to(tg_hi.dtype)
                wr_odd = (gv * hlg_odd + gv_odd * hlg).to(tg_hi.dtype)
            else:
                wo = (hlg * rg + lg * hrg).to(fg_hi.dtype)
                wl = (gv * hrg).to(tg_hi.dtype)
                wr = (gv * hlg).to(tg_hi.dtype)
            tgt_hi = tl.trans(tg_hi)
            ao_hi += tl.dot(tl.trans(fg_hi), wo, input_precision="ieee")
            al_hi += tl.dot(tgt_hi, wl, input_precision="ieee")
            ar_hi += tl.dot(tgt_hi, wr, input_precision="ieee")
            if P_LO > 0:
                tgt_lo = tl.trans(tg_lo)
                ao_lo += tl.dot(
                    tl.trans(fg_lo),
                    wo_odd if EVEN_COUNT else wo,
                    input_precision="ieee",
                )
                al_lo += tl.dot(
                    tgt_lo, wl_odd if EVEN_COUNT else wl, input_precision="ieee"
                )
                ar_lo += tl.dot(
                    tgt_lo, wr_odd if EVEN_COUNT else wr, input_precision="ieee"
                )

        tl.store(ggo_ptr + ggo_hi, ao_hi.to(ggo_ptr.dtype.element_ty), mask=m_hi)
        tl.store(g2l_ptr + g2l_hi, al_hi.to(g2l_ptr.dtype.element_ty), mask=m_hi)
        tl.store(g2r_ptr + g2r_hi, ar_hi.to(g2r_ptr.dtype.element_ty), mask=m_hi)
        if P_LO > 0:
            tl.store(ggo_ptr + ggo_lo, ao_lo.to(ggo_ptr.dtype.element_ty), mask=m_lo)
            tl.store(g2l_ptr + g2l_lo, al_lo.to(g2l_ptr.dtype.element_ty), mask=m_lo)
            tl.store(g2r_ptr + g2r_lo, ar_lo.to(g2r_ptr.dtype.element_ty), mask=m_lo)


def _next_pow2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _pack(value: Tensor, n_frames: int) -> tuple[Tensor, _Shape]:
    """Reorder ``(N, D, F, K*C)`` to the compact ``(N*F, P, C)`` layout.

    The focus axis strides between the degree and frame axes of the logical
    slot ``p = (d, k)``; one contiguous copy at coefficient resolution is a
    small fraction of the grid-field traffic the kernels avoid.
    """
    n_batch, coeff_dim, n_focus, kc = value.shape
    c_per = kc // n_frames
    packed = (
        value.reshape(n_batch, coeff_dim, n_focus, n_frames, c_per)
        .permute(0, 2, 1, 3, 4)
        .reshape(n_batch * n_focus, coeff_dim * n_frames, c_per)
        .contiguous()
    )
    return packed, (n_batch, coeff_dim, n_focus, kc)


def _unpack(value: Tensor, shape: _Shape, n_frames: int) -> Tensor:
    # The permute back to the frame-packed layout materializes: the operator
    # contract (and the fake tensors the compile pipeline reasons with)
    # promises contiguous outputs.
    n_batch, coeff_dim, n_focus, kc = shape
    return (
        value.reshape(n_batch, n_focus, coeff_dim, n_frames, kc // n_frames)
        .permute(0, 2, 1, 3, 4)
        .reshape(n_batch, coeff_dim, n_focus, kc)
        .contiguous()
    )


#: Operand dtypes that reach the 16-bit tensor-core path.
_HALF_PRECISION = (torch.float16, torch.bfloat16)


def _built_in_launch_config(
    device_name: str, shape_key: _ShapeKey
) -> _LaunchConfig | None:
    """Return the built-in launch for one exact grid-pair shape."""
    return device_table(device_name, GRID_PAIR_CONFIGS).get(shape_key)


def _wide_tile_needs_two_warpgroups(
    device: torch.device, block_g: int, dtype: torch.dtype
) -> bool:
    """Return whether a 16-bit ``BLOCK_G >= 64`` grid tile requires two warpgroups.

    Pre-Blackwell GPUs (compute capability < 10.0) lower 16-bit warpgroup MMAs
    over a wide grid tile with an under-covered shared-memory descriptor when
    dispatched with a single warpgroup, corrupting first- and second-order
    backwards. Compute capability >= 10.0 uses the tcgen05 MMA path and keeps
    its single-warpgroup launch schedule.
    """
    if block_g < 64 or dtype not in _HALF_PRECISION or not is_nvidia(device):
        return False
    return torch.cuda.get_device_capability(device) < (10, 0)


def _slot_partition(p_dim: int, even_count: int) -> tuple[int, int]:
    """Split the coefficient axis into power-of-two contraction tiles."""
    # The slot axis is covered by the largest power of two below the count
    # plus an optional low segment for the remainder, so 147 (degree six)
    # pads to 128 + 32 and 75 (degree four) to 64 + 16 instead of the next
    # power of two. The high segment keeps the tensor-core minimum of 16.
    if even_count:
        return tile_width(even_count), tile_width(p_dim - even_count)
    p_hi = max(16, 1 << (p_dim.bit_length() - 1))
    p_lo = tile_width(p_dim - p_hi) if p_dim > p_hi else 0
    return p_hi, p_lo


def _launch_kwargs(
    shape_key: _ShapeKey,
    config: _LaunchConfig,
    even_count: int,
    device: torch.device,
) -> dict[str, int | bool]:
    """Share static geometry and tile parameters between validation and execution."""
    _, p_dim, c_per, n_focus, n_frames, packed, n_grid, dtype = shape_key
    p_hi, p_lo = _slot_partition(p_dim, even_count)
    c_blk, block_g, stages = config
    wide = _wide_tile_needs_two_warpgroups(device, block_g, dtype)
    return {
        "n_grid": n_grid,
        "PACKED": packed,
        "N_FOCUS": n_focus,
        "N_FRAMES": n_frames,
        "EVEN_COUNT": even_count,
        "P_DIM": p_dim,
        "P_HI": p_hi,
        "P_LO": p_lo,
        "C_ALL": c_per,
        "C_BLK": c_blk,
        "BLOCK_G": block_g,
        "num_warps": 8 if c_blk >= 64 or wide else 4,
        "num_stages": stages,
    }


@lru_cache
def _select_launch_config(
    kernel: JITFunction,
    device: torch.device,
    shape_key: _ShapeKey,
    signature: tuple[torch.dtype | int, ...],
    n_acc: int,
    even_count: int = 0,
) -> _LaunchConfig | None:
    """Compile and load candidates without allocating or executing their inputs.

    Tile resources depend on the static coefficient geometry and operand
    dtypes. Non-unit stride placeholders avoid specializing a dynamic batch size.
    Triton's ``warmup`` accepts dtypes in place of tensor operands and
    compiles the real device binary without dereferencing a pointer. Loading
    its handles checks the device's resource limits before a configuration
    enters the cache or a traced graph. Fake-tensor tracing therefore makes
    the same choice as eager execution.

    The probe admits a tile configuration, not a byte-identical runtime binary.
    Scalar and pointer-alignment specialization of the actual launch can still
    produce a separate compiled artifact.

    The channel cap keeps the ``n_acc`` fp32 accumulator tiles register
    resident. Exact shared-memory requirements are checked by Triton, whose
    staging and transpose storage depend on the compiler and target device.
    A swept configuration has priority but must pass the same validation.
    ``None`` records that the reference composition must serve this layout.
    """
    _, p_dim, c_per, *_ = shape_key
    p_hi, p_lo = _slot_partition(p_dim, even_count)
    p_eff = p_hi + p_lo
    c_top = min(64, _next_pow2(c_per), max(16, _next_pow2(4096 // (n_acc * p_eff))))
    preferred = _built_in_launch_config(torch.cuda.get_device_name(device), shape_key)
    candidates = [
        (c_blk, block_g, stages)
        for c_blk in (c_top, 32, 16)
        if c_blk <= c_top
        for block_g, stages in ((64, 2), (32, 2), (32, 1), (16, 1))
    ]
    if preferred is not None:
        candidates.insert(0, preferred)
    with torch.cuda.device(device):
        for config in dict.fromkeys(candidates):
            try:
                compiled = kernel.warmup(
                    *signature,
                    grid=(1, 1),
                    **_launch_kwargs(shape_key, config, even_count, device),
                )
                compiled._init_handles()
            except triton.runtime.errors.OutOfResources:
                continue
            return config
    return None


def _kernel_layout(
    values: tuple[Tensor, ...],
    n_frames: int,
) -> tuple[tuple[Tensor, ...], int, _Shape | None]:
    """Select the coefficient layout used by the Triton kernels.

    A contiguous single-focus operand admits a packed view. Multiple
    focuses, split channel groups and broadcast gradients use the original
    strides to avoid materializing a copy of each coefficient array.
    Physical strides remain runtime kernel arguments so a degree-major view
    whose coefficient stride depends on the node count reuses one compiled
    graph. The trailing coefficient geometry remains kernel-specialized.
    """
    if values[0].shape[2] != 1 or not all(value.is_contiguous() for value in values):
        return values, n_frames, None
    shape = (values[0].shape[0], *(int(size) for size in values[0].shape[1:]))
    packed = tuple(_pack(value, n_frames)[0].unsqueeze(2) for value in values)
    return packed, 1, shape


def _restore_layout(
    value: Tensor,
    shape: _Shape | None,
    n_frames: int,
) -> Tensor:
    """Restore a single-focus packed result to the operator contract."""
    if shape is None:
        return value
    return _unpack(value.squeeze(2), shape, n_frames)


def _eager_packed(
    op: str,
    to_grid: Tensor,
    from_grid: Tensor,
    *tensors: Tensor,
) -> tuple[Tensor, ...]:
    """Eager einsum fallback on the packed layout.

    Serves layouts for which no candidate tile fits the target device's
    resources. The composition remains visible to the compiler when resource
    validation rejects every fused configuration during tracing.
    """
    tg = to_grid
    fg = from_grid
    if op == "fwd":
        (lp, rp) = tensors
        return (
            torch.einsum(
                "gp,ngc->npc",
                fg,
                torch.einsum("gp,npc->ngc", tg, lp)
                * torch.einsum("gp,npc->ngc", tg, rp),
            ),
        )
    if op == "bwd":
        (gp, lp, rp) = tensors
        gv = torch.einsum("gp,npc->ngc", fg, gp)
        lg = torch.einsum("gp,npc->ngc", tg, lp)
        rg = torch.einsum("gp,npc->ngc", tg, rp)
        return (
            torch.einsum("gp,ngc->npc", tg, gv * rg),
            torch.einsum("gp,ngc->npc", tg, gv * lg),
        )
    (hlp, hrp, gp, lp, rp) = tensors
    gv = torch.einsum("gp,npc->ngc", fg, gp)
    lg = torch.einsum("gp,npc->ngc", tg, lp)
    rg = torch.einsum("gp,npc->ngc", tg, rp)
    hlg = torch.einsum("gp,npc->ngc", tg, hlp)
    hrg = torch.einsum("gp,npc->ngc", tg, hrp)
    return (
        torch.einsum("gp,ngc->npc", fg, hlg * rg + lg * hrg),
        torch.einsum("gp,ngc->npc", tg, gv * hrg),
        torch.einsum("gp,ngc->npc", tg, gv * hlg),
    )


def _eager_projected(
    op: str,
    to_grid: Tensor,
    from_grid: Tensor,
    order: Tensor | None,
    even_count: int,
    *tensors: Tensor,
) -> tuple[Tensor, ...]:
    """Evaluate the parity-split identities when no fused tile fits."""
    if order is None:
        return _eager_packed(op, to_grid, from_grid, *tensors)
    even, odd = order[:even_count], order[even_count:]
    restore = torch.argsort(order)

    def read(matrix: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        return tuple(
            torch.einsum(
                "gp,npc->ngc",
                matrix.index_select(1, index),
                value.index_select(1, index),
            )
            for index in (even, odd)
        )

    def analyze(matrix: Tensor, a: Tensor, b: Tensor) -> Tensor:
        result = [
            torch.einsum("gp,ngc->npc", matrix.index_select(1, index), field)
            for index, field in ((even, a), (odd, b))
        ]
        return torch.cat(result, dim=1).index_select(1, restore)

    if op == "fwd":
        le, lo = read(to_grid, tensors[0])
        re, ro = read(to_grid, tensors[1])
        return (analyze(from_grid, le * re + lo * ro, le * ro + lo * re),)
    go, left, right = tensors[-3:]
    ge, go_field = read(from_grid, go)
    le, lo = read(to_grid, left)
    re, ro = read(to_grid, right)
    if op == "bwd":
        return (
            analyze(to_grid, ge * re + go_field * ro, ge * ro + go_field * re),
            analyze(to_grid, ge * le + go_field * lo, ge * lo + go_field * le),
        )
    hle, hlo = read(to_grid, tensors[0])
    hre, hro = read(to_grid, tensors[1])
    return (
        analyze(
            from_grid,
            hle * re + hlo * ro + le * hre + lo * hro,
            hle * ro + hlo * re + le * hro + lo * hre,
        ),
        analyze(to_grid, ge * hre + go_field * hro, ge * hro + go_field * hre),
        analyze(to_grid, ge * hle + go_field * hlo, ge * hlo + go_field * hle),
    )


def _grid_product(
    op: str,
    kernel: JITFunction | None,
    values: tuple[Tensor, ...],
    n_outputs: int,
    to_grid: Tensor,
    from_grid: Tensor,
    n_frames: int,
    parity_order: Tensor | None,
    even_count: int,
) -> tuple[Tensor, ...]:
    """Run a grid product or its derivatives, sharing layout and resource checks."""
    tg = to_grid.contiguous()
    fg = from_grid.contiguous()
    inputs, kernel_frames, shape = _kernel_layout(values, n_frames)
    value = inputs[-2]
    coeff_dim, n_focus, channels = (guard_int(size) for size in value.shape[1:])
    kernel_frames = guard_int(kernel_frames)
    c_per = channels // kernel_frames
    shape_key = (
        op,
        coeff_dim * kernel_frames,
        c_per,
        n_focus,
        kernel_frames,
        shape is not None,
        guard_int(tg.shape[0]),
        value.dtype,
    )

    def arguments(
        outputs: tuple[Tensor, ...],
    ) -> tuple[Tensor | int | torch.SymInt, ...]:
        strides = tuple(
            stride for operand in (*inputs, *outputs) for stride in operand.stride()
        )
        order = parity_order if parity_order is not None else tg
        return (*inputs, tg, fg, order, *outputs, *strides)

    # The output operands mirror the last inputs in rank and dtype. Warmup
    # uses placeholder strides and needs no output storage.
    config = None
    if kernel is not None:
        prototypes = inputs[-n_outputs:]
        signature = tuple(
            arg.dtype if isinstance(arg, Tensor) else 2 for arg in arguments(prototypes)
        )
        config = _select_launch_config(
            kernel, value.device, shape_key, signature, n_outputs, even_count
        )
    if config is not None:
        outputs = tuple(
            torch.empty_like(operand, memory_format=torch.contiguous_format)
            for operand in prototypes
        )
        c_blk = config[0]
        grid = (value.shape[0] * n_focus, (c_per + c_blk - 1) // c_blk)
        wrap_triton(kernel)[grid](
            *arguments(outputs),
            **_launch_kwargs(shape_key, config, even_count, value.device),
        )
        return tuple(_restore_layout(out, shape, n_frames) for out in outputs)

    if shape is None:
        shape = tuple(values[0].shape)
        packed = tuple(_pack(value, n_frames)[0] for value in values)
    else:
        packed = tuple(value.squeeze(2) for value in inputs)
    result = _eager_projected(op, tg, fg, parity_order, even_count, *packed)
    return tuple(_unpack(out, shape, n_frames) for out in result)


def _triton_kernel(
    kernel: JITFunction | None,
    values: tuple[Tensor, ...],
    to_grid: Tensor,
    from_grid: Tensor,
    parity_order: Tensor | None,
) -> JITFunction | None:
    """Select the Triton kernel only when all operands match its device and dtype."""
    reference = values[0]
    if (
        kernel is not None
        and supports_tensor(reference)
        and all(
            tensor.device == reference.device and tensor.dtype is reference.dtype
            for tensor in (*values[1:], to_grid, from_grid)
        )
        and (parity_order is None or parity_order.device == reference.device)
    ):
        return kernel
    return None


def _train_impl(
    left: Tensor,
    right: Tensor,
    to_grid: Tensor,
    from_grid: Tensor,
    n_frames: int,
    parity_order: Tensor | None = None,
    even_count: int = 0,
) -> Tensor:
    kernel = _grid_pair_fwd_kernel if TRITON_AVAILABLE else None
    values = (left, right)
    return _grid_product(
        "fwd",
        _triton_kernel(kernel, values, to_grid, from_grid, parity_order),
        values,
        1,
        to_grid,
        from_grid,
        n_frames,
        parity_order,
        even_count,
    )[0]


_train_op = torch.library.triton_op(
    "sezm_triton::grid_pair_train",
    _train_impl,
    mutates_args=(),
)


@_train_op.register_fake
def _(left, right, to_grid, from_grid, n_frames, parity_order=None, even_count=0):
    del right, to_grid, from_grid, n_frames, parity_order, even_count
    return left.new_empty(left.shape)


def _train_bwd_impl(
    grad_out: Tensor,
    left: Tensor,
    right: Tensor,
    to_grid: Tensor,
    from_grid: Tensor,
    n_frames: int,
    parity_order: Tensor | None = None,
    even_count: int = 0,
) -> tuple[Tensor, Tensor]:
    kernel = _grid_pair_bwd_kernel if TRITON_AVAILABLE else None
    values = (grad_out, left, right)
    return _grid_product(
        "bwd",
        _triton_kernel(kernel, values, to_grid, from_grid, parity_order),
        values,
        2,
        to_grid,
        from_grid,
        n_frames,
        parity_order,
        even_count,
    )


_train_bwd_op = torch.library.triton_op(
    "sezm_triton::grid_pair_train_bwd",
    _train_bwd_impl,
    mutates_args=(),
)


@_train_bwd_op.register_fake
def _(
    grad_out, left, right, to_grid, from_grid, n_frames, parity_order=None, even_count=0
):
    del grad_out, to_grid, from_grid, n_frames, parity_order, even_count
    return left.new_empty(left.shape), right.new_empty(right.shape)


def _train_bwd2_impl(
    h_gl: Tensor,
    h_gr: Tensor,
    grad_out: Tensor,
    left: Tensor,
    right: Tensor,
    to_grid: Tensor,
    from_grid: Tensor,
    n_frames: int,
    parity_order: Tensor | None = None,
    even_count: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    kernel = _grid_pair_bwd2_kernel if TRITON_AVAILABLE else None
    values = (h_gl, h_gr, grad_out, left, right)
    return _grid_product(
        "bwd2",
        _triton_kernel(kernel, values, to_grid, from_grid, parity_order),
        values,
        3,
        to_grid,
        from_grid,
        n_frames,
        parity_order,
        even_count,
    )


_train_bwd2_op = torch.library.triton_op(
    "sezm_triton::grid_pair_train_bwd2",
    _train_bwd2_impl,
    mutates_args=(),
)


@_train_bwd2_op.register_fake
def _(
    h_gl,
    h_gr,
    grad_out,
    left,
    right,
    to_grid,
    from_grid,
    n_frames,
    parity_order=None,
    even_count=0,
):
    del h_gl, h_gr, grad_out, to_grid, from_grid, n_frames, parity_order, even_count
    return (
        left.new_empty(left.shape),
        left.new_empty(left.shape),
        right.new_empty(right.shape),
    )


def _train_bwd_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    grad_out, left, right, to_grid, from_grid, n_frames, parity_order, even_count = (
        inputs
    )
    ctx.save_for_backward(grad_out, left, right, to_grid, from_grid, parity_order)
    ctx.set_materialize_grads(False)
    ctx.n_frames = n_frames
    ctx.even_count = even_count


def _train_bwd_backward(ctx: Any, h_gl: Tensor | None, h_gr: Tensor | None) -> tuple:
    """Second order of the pair product, force-loss regime.

    Each input gradient is bilinear in the output cotangent and the
    opposite input. The projection matrices are constant.
    """
    if h_gl is None and h_gr is None:
        return (None,) * 8
    grad_out, left, right, to_grid, from_grid, parity_order = ctx.saved_tensors
    ggo, g2_left, g2_right = _train_bwd2_op(
        h_gl if h_gl is not None else torch.zeros_like(left),
        h_gr if h_gr is not None else torch.zeros_like(right),
        grad_out,
        left,
        right,
        to_grid,
        from_grid,
        int(ctx.n_frames),
        parity_order,
        int(ctx.even_count),
    )
    return ggo, g2_left, g2_right, None, None, None, None, None


_train_bwd_op.register_autograd(
    _train_bwd_backward, setup_context=_train_bwd_setup_context
)


def _train_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    left, right, to_grid, from_grid, n_frames, parity_order, even_count = inputs
    ctx.save_for_backward(left, right, to_grid, from_grid, parity_order)
    ctx.set_materialize_grads(False)
    ctx.n_frames = n_frames
    ctx.even_count = even_count


def _train_backward(ctx: Any, grad_out: Tensor | None) -> tuple:
    left, right, to_grid, from_grid, parity_order = ctx.saved_tensors
    if grad_out is None:
        return (None,) * 7
    g_left, g_right = _train_bwd_op(
        grad_out,
        left,
        right,
        to_grid,
        from_grid,
        int(ctx.n_frames),
        parity_order,
        int(ctx.even_count),
    )
    return g_left, g_right, None, None, None, None, None


_train_op.register_autograd(_train_backward, setup_context=_train_setup_context)

# Under CUDA bfloat16 autocast, cast every floating-point input to bfloat16
# so the kernels do not mix bfloat16 activations with float32 projectors.
# CUDA float16 autocast is gated out by callers because register_autocast
# pins bfloat16 regardless of the active autocast dtype.
_train_op.register_autocast("cuda", torch.bfloat16)
_train_bwd_op.register_autocast("cuda", torch.bfloat16)


def grid_pair_train(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
    n_frames: int,
    parity_order: Tensor | None = None,
    even_count: int = 0,
) -> torch.Tensor:
    """
    Evaluate the pair product on frame-packed operands, differentiably.

    Parameters
    ----------
    left, right : torch.Tensor
        Coefficient operands with shape (N, D, F, K * C), where ``K`` is the
        frame count and the slot axis of the projectors runs (d, k).
    to_grid : torch.Tensor
        Coefficient-to-grid projector with shape (G, D * K).
    from_grid : torch.Tensor
        Grid-to-coefficient projector, transposed to shape (G, D * K).
    n_frames : int
        Frame count ``K`` packed along the trailing operand axis.
    parity_order : torch.Tensor, optional
        Permutation of coefficient slots with the even-degree slots first.
        Supply together with ``even_count`` for inversion projection.
    even_count : int, default=0
        Number of even-degree slots in ``parity_order``.

    Returns
    -------
    torch.Tensor
        Coefficient result with shape (N, D, F, K * C).
    """
    if parity_order is None:
        if even_count != 0:
            raise ValueError("A nonzero even_count requires a parity_order")
    else:
        slots = to_grid.shape[1]
        if parity_order.shape != (slots,) or not 0 < even_count < slots:
            raise ValueError(
                f"Expected {slots} parity slots split into even and odd groups, "
                f"got shape {parity_order.shape} and even_count={even_count}"
            )
        parity_order = parity_order.contiguous()
    return _train_op(
        left, right, to_grid, from_grid, int(n_frames), parity_order, int(even_count)
    )
