# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: ANN001, ANN202
"""Inference-only SO(2) mixing stack with compensated fp16 dot products.

Each operand splits into a rounded head and a residual tail. The head-head
product accumulates separately from the head-tail and tail-head corrections
in float32. Tails are scaled by 2**11 to limit underflow. The activation
is scaled by 2**-4 before splitting and the epilogue reverses both scales.
Inputs and weights must fit the fp16 head after scaling.

The three-dot loop depends on Triton pipeline scheduling. Changes to these
kernels require renewed finite-output and float64 checks of every schedule
in stack_fp16x3_configs, including both plain and parity layouts.

The stack returns edge-major local features and saved pre-activations.
It omits the final layer input returned by the FP32 stack. The backward
computes input and optional competition-weight gradients.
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

from . import (
    TRITON_AVAILABLE,
    has_no_edges,
    supports_tensor,
)
from .gated_activation import (
    _launch_gate,
    _launch_stack_point_backward,
    _point_backward_schedule,
)
from .so2_stack import (
    _GemmConfig,
    _launch_grad_alpha,
    _mixing_stack_backward_reference,
    _mixing_stack_reference,
)
from .tile_configs import (
    GATE_BMM_MIN_FOCUS_DIM,
    gate_config,
    stack_fp16x3_configs,
)

__all__ = ["mixing_stack_fp16x3"]

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _split_fp16_kernel(
        w_ptr,  # (numel,) fp32 weights, contiguous
        hi_ptr,  # (numel,) fp16 head out
        lo_ptr,  # (numel,) fp16 tail out (pre-scaled by 2^11)
        numel,
        BLOCK: tl.constexpr,
    ):
        """Two-term fp16 split evaluated inside Triton.

        The split must not be expressed as aten operations: Inductor's
        codegen keeps pointwise intermediates in fp32 and elides the
        ``fp32 -> fp16 -> fp32`` rounding round-trip, which turns the tail
        into exact zero and silently disables the compensation on the
        compiled path.  A Triton kernel is an opaque leaf for Inductor and
        its ``.to`` conversions round as written.
        """
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        hi = w.to(tl.float16)
        lo = ((w - hi.to(tl.float32)) * 2048.0).to(tl.float16)
        tl.store(hi_ptr + offs, hi, mask=mask)
        tl.store(lo_ptr + offs, lo, mask=mask)

    @triton.jit
    def _dot_fp16x3(a, bh, bl, acc, acc2):
        """fp16x3 compensated dot with prescaled head / scaled-tail terms.

        The activation tile is scaled by ``2^-4`` before the split and its
        tail by a further ``2^11``; the epilogue applies the matching inverse
        factors (``2^4`` on the head accumulator, ``2^4 * 2^-11`` on the tail
        accumulator).
        """
        a_s = a * 0.0625
        a_hi = a_s.to(tl.float16)
        a_lo = ((a_s - a_hi.to(tl.float32)) * 2048.0).to(tl.float16)
        acc = tl.dot(a_hi, bh, acc)
        acc2 = tl.dot(a_hi, bl, acc2)
        acc2 = tl.dot(a_lo, bh, acc2)
        return acc, acc2

    @triton.jit
    def _stack_fp16x3_m0_kernel(
        u_ptr,  # (F, E, ROW) layer input
        wh_ptr,  # (NL, F, M0, M0) fp16 weight head
        wl_ptr,  # (NL, F, M0, M0) fp16 weight tail (pre-scaled by 2^11)
        alpha_ptr,  # (E, F) competition weight (identity epilogue only)
        v_ptr,  # z_all stack (EPILOGUE 0) or the final output (EPILOGUE 1)
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        EPILOGUE: tl.constexpr,  # 0: store raw z; 1: residual (+ alpha) output
        V_EDGE_MAJOR: tl.constexpr,  # v is (E, F, ROW); else focus-major
        APPLY_ALPHA: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """``m = 0`` block GEMM ``z = u[:, :M0] @ W0`` (fp16x3 inner product).

        Output strides are derived in-kernel from the layout flag on int64
        offsets: a host-side ``n_edge * ROW`` scalar argument would be
        specialized to int32 by the first (small) compilation and overflow
        on systems beyond ~2^31 / ROW edges.
        """
        M0: tl.constexpr = (L + 1) * CF
        ROW: tl.constexpr = (3 * L + 1) * CF
        NT: tl.constexpr = (M0 + BLOCK_N - 1) // BLOCK_N

        pid = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)
        pid_m = pid // NT
        pid_n = pid % NT

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        u_row = u_ptr + fid * n_edge * ROW + offs_m * ROW
        offs_k = tl.arange(0, BLOCK_K)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < M0

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        a_ptrs = u_row[:, None] + offs_k[None, :]
        w_off = (
            (layer * n_focus + fid) * M0 * M0 + offs_k[:, None] * M0 + offs_n[None, :]
        )
        for k0 in range(0, M0, BLOCK_K):
            km = (k0 + offs_k) < M0
            a = tl.load(a_ptrs, mask=mm & km[None, :], other=0.0)
            bh = tl.load(wh_ptr + w_off, mask=km[:, None] & n_mask[None, :], other=0.0)
            bl = tl.load(wl_ptr + w_off, mask=km[:, None] & n_mask[None, :], other=0.0)
            acc, acc2 = _dot_fp16x3(a, bh, bl, acc, acc2)
            a_ptrs += BLOCK_K
            w_off += BLOCK_K * M0
        acc = acc * 16.0 + acc2 * 0.0078125  # 2^4 head, 2^4 * 2^-11 tail unscale

        if EPILOGUE == 1:
            u_t = tl.load(
                u_row[:, None] + offs_n[None, :], mask=mm & n_mask[None, :], other=0.0
            )
            acc = acc + u_t
            if APPLY_ALPHA:
                alpha = tl.load(
                    alpha_ptr + offs_m * n_focus + fid, mask=m_mask, other=0.0
                )
                acc = acc * alpha[:, None]
            if V_EDGE_MAJOR:
                v_row = v_ptr + fid * ROW + offs_m * (n_focus * ROW)
            else:
                v_row = v_ptr + fid * n_edge * ROW + offs_m * ROW
            tl.store(v_row[:, None] + offs_n[None, :], acc, mask=mm & n_mask[None, :])
        else:
            z_row = v_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
            tl.store(z_row[:, None] + offs_n[None, :], acc, mask=mm & n_mask[None, :])

    @triton.jit
    def _stack_fp16x3_m1_kernel(
        u_ptr,
        wh_ptr,  # (NL, F, M1, M1) fp16 weight head
        wl_ptr,  # (NL, F, M1, M1) fp16 weight tail (pre-scaled by 2^11)
        sig_ptr,  # (F, E, L*CF) gate sigmoids (HAS_GATE)
        alpha_ptr,
        v_ptr,
        z_ptr,
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        HAS_GATE: tl.constexpr,
        V_EDGE_MAJOR: tl.constexpr,  # v is (E, F, ROW); else focus-major
        APPLY_ALPHA: tl.constexpr,
        SAVE_Z: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PARITY: tl.constexpr = False,
    ):
        """``|m| = 1`` block GEMM with the gate / residual / alpha epilogue."""
        M0: tl.constexpr = (L + 1) * CF
        M1: tl.constexpr = (1 if PARITY else 2) * L * CF
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF
        NT_HALF: tl.constexpr = (M1 + BLOCK_N - 1) // BLOCK_N
        NT: tl.constexpr = (2 if PARITY else 1) * NT_HALF

        pid = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)
        pid_m = pid // NT
        pid_n = pid % NT

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        u_row = u_ptr + fid * n_edge * ROW + offs_m * ROW
        offs_k = tl.arange(0, BLOCK_K)
        sign = pid_n // NT_HALF if PARITY else 0
        offs_n = (pid_n % NT_HALF) * BLOCK_N + tl.arange(0, BLOCK_N)
        out_n = sign * M1 + offs_n
        n_mask = offs_n < M1

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        a_ptrs = u_row[:, None] + (M0 + sign * M1 + offs_k)[None, :]
        w_off = (
            (layer * n_focus + fid) * M1 * M1 + offs_k[:, None] * M1 + offs_n[None, :]
        )
        for k0 in range(0, M1, BLOCK_K):
            km = (k0 + offs_k) < M1
            a = tl.load(a_ptrs, mask=mm & km[None, :], other=0.0)
            bh = tl.load(wh_ptr + w_off, mask=km[:, None] & n_mask[None, :], other=0.0)
            bl = tl.load(wl_ptr + w_off, mask=km[:, None] & n_mask[None, :], other=0.0)
            acc, acc2 = _dot_fp16x3(a, bh, bl, acc, acc2)
            a_ptrs += BLOCK_K
            w_off += BLOCK_K * M1
        acc = acc * 16.0 + acc2 * 0.0078125  # 2^4 head, 2^4 * 2^-11 tail unscale

        if SAVE_Z:
            z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
            tl.store(
                z_row[:, None] + (M0 + out_n)[None, :], acc, mask=mm & n_mask[None, :]
            )
        if HAS_GATE:
            # Both |m| = 1 stripes of degree group g share gate group g.
            sig_cols = ((out_n // CF) % L) * CF + (out_n % CF)
            sig = tl.load(
                sig_ptr + (fid * n_edge + offs_m)[:, None] * LG + sig_cols[None, :],
                mask=mm & n_mask[None, :],
                other=0.0,
            )
            acc = acc * sig
        u_t = tl.load(
            u_row[:, None] + (M0 + out_n)[None, :],
            mask=mm & n_mask[None, :],
            other=0.0,
        )
        acc = acc + u_t
        if APPLY_ALPHA:
            alpha = tl.load(alpha_ptr + offs_m * n_focus + fid, mask=m_mask, other=0.0)
            acc = acc * alpha[:, None]
        if V_EDGE_MAJOR:
            v_row = v_ptr + fid * ROW + offs_m * (n_focus * ROW)
        else:
            v_row = v_ptr + fid * n_edge * ROW + offs_m * ROW
        tl.store(v_row[:, None] + (M0 + out_n)[None, :], acc, mask=mm & n_mask[None, :])

    @triton.jit
    def _stack_fp16x3_bwd_kernel(
        gz_ptr,  # (F, E, ROW), or the raw upstream gradient when FOLD_ALPHA
        res_ptr,  # (F, E, ROW) residual gradient source; unread if FOLD_ALPHA
        wh_ptr,  # (NL, F, MB, MB) fp16 transposed weight head of this block
        wl_ptr,  # (NL, F, MB, MB) fp16 transposed weight tail (2^11-scaled)
        alpha_ptr,
        gu_ptr,  # (F, E, ROW) layer-input gradient
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        IS_M1: tl.constexpr,  # 0: m = 0 block (offset 0), 1: |m| = 1 block
        G_EDGE_MAJOR: tl.constexpr,  # gz is (E, F, ROW); else focus-major
        FOLD_ALPHA: tl.constexpr,  # gz = g * alpha on the fly; residual == gz
        RES_IS_GZ: tl.constexpr,  # residual equals gz (final layer, no alpha)
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PARITY: tl.constexpr = False,
    ):
        """Backward GEMM ``g_u = residual + gz @ W^T`` for one ``|m|`` block.

        The two blocks are separate launches (``IS_M1`` 0 / 1) so each
        pipelines with its own swept schedule instead of sharing one
        compromise configuration.
        """
        M0: tl.constexpr = (L + 1) * CF
        MB: tl.constexpr = ((1 if PARITY else 2) * L * CF) if IS_M1 else ((L + 1) * CF)
        OFF: tl.constexpr = M0 if IS_M1 else 0
        ROW: tl.constexpr = (3 * L + 1) * CF
        NT_HALF: tl.constexpr = (MB + BLOCK_N - 1) // BLOCK_N
        NT: tl.constexpr = (2 if PARITY and IS_M1 else 1) * NT_HALF

        pid = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)
        pid_m = pid // NT
        pid_n = pid % NT

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        offs_k = tl.arange(0, BLOCK_K)
        sign = pid_n // NT_HALF if PARITY and IS_M1 else 0
        offs_n = (pid_n % NT_HALF) * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < MB

        if G_EDGE_MAJOR:
            gz_row = gz_ptr + fid * ROW + offs_m * (n_focus * ROW)
        else:
            gz_row = gz_ptr + fid * n_edge * ROW + offs_m * ROW
        gu_row = gu_ptr + fid * n_edge * ROW + offs_m * ROW
        if FOLD_ALPHA:
            alpha = tl.load(alpha_ptr + offs_m * n_focus + fid, mask=m_mask, other=0.0)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        a_ptrs = gz_row[:, None] + (OFF + sign * MB + offs_k)[None, :]
        w_off = (
            (layer * n_focus + fid) * MB * MB + offs_k[:, None] * MB + offs_n[None, :]
        )
        for k0 in range(0, MB, BLOCK_K):
            km = (k0 + offs_k) < MB
            a = tl.load(a_ptrs, mask=mm & km[None, :], other=0.0)
            if FOLD_ALPHA:
                a = a * alpha[:, None]
            bh = tl.load(wh_ptr + w_off, mask=km[:, None] & n_mask[None, :], other=0.0)
            bl = tl.load(wl_ptr + w_off, mask=km[:, None] & n_mask[None, :], other=0.0)
            acc, acc2 = _dot_fp16x3(a, bh, bl, acc, acc2)
            a_ptrs += BLOCK_K
            w_off += BLOCK_K * MB
        acc = acc * 16.0 + acc2 * 0.0078125  # 2^4 head, 2^4 * 2^-11 tail unscale

        col0 = OFF + sign * MB + offs_n
        if FOLD_ALPHA:
            res = tl.load(
                gz_row[:, None] + col0[None, :], mask=mm & n_mask[None, :], other=0.0
            )
            res = res * alpha[:, None]
        elif RES_IS_GZ:
            res = tl.load(
                gz_row[:, None] + col0[None, :], mask=mm & n_mask[None, :], other=0.0
            )
        else:
            res_row = res_ptr + fid * n_edge * ROW + offs_m * ROW
            res = tl.load(
                res_row[:, None] + col0[None, :], mask=mm & n_mask[None, :], other=0.0
            )
        tl.store(gu_row[:, None] + col0[None, :], acc + res, mask=mm & n_mask[None, :])


def _split_fp16(w: Tensor) -> tuple[Tensor, Tensor]:
    """Split contiguous weights into a head and a tail scaled by 2**11."""
    w = w.contiguous()
    hi = torch.empty(w.shape, device=w.device, dtype=torch.float16)
    lo = torch.empty(w.shape, device=w.device, dtype=torch.float16)
    numel = w.numel()
    block = 1024
    wrap_triton(_split_fp16_kernel)[(triton.cdiv(numel, block),)](
        w.view(-1), hi.view(-1), lo.view(-1), numel, BLOCK=block
    )
    return hi, lo


def _validated_configs(
    w1: Tensor, focus_dim: int, lmax: int
) -> tuple[_GemmConfig, _GemmConfig, _GemmConfig, _GemmConfig]:
    """Require validated forward and backward tiles for the selected layout."""
    parity = w1.shape[-1] != 2 * lmax * focus_dim
    configs = stack_fp16x3_configs(focus_dim, lmax, parity, device=w1.device)
    if configs is None:
        raise RuntimeError(
            f"No validated fp16x3 schedule for {w1.device}, focus_dim={focus_dim}, "
            f"lmax={lmax}, parity={parity}. Use the FP32 mixing stack for this shape."
        )
    return configs


def _launch_m0(
    u: Tensor,
    w0: tuple[Tensor, Tensor],
    alpha: Tensor,
    out: Tensor,
    layer: int,
    lmax: int,
    focus_dim: int,
    config: _GemmConfig,
    *,
    final: bool,
    apply_alpha: bool,
) -> None:
    bm, bn, bk, warps, stages = config
    n_focus, n_edge = u.shape[:2]
    tiles = triton.cdiv((lmax + 1) * focus_dim, bn)
    wrap_triton(_stack_fp16x3_m0_kernel)[(triton.cdiv(n_edge, bm) * tiles, n_focus)](
        u,
        *w0,
        alpha,
        out,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        EPILOGUE=int(final),
        V_EDGE_MAJOR=final,
        APPLY_ALPHA=apply_alpha,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=warps,
        num_stages=stages,
    )


def _launch_m1(
    u: Tensor,
    w1: tuple[Tensor, Tensor],
    sig: Tensor,
    alpha: Tensor,
    out: Tensor,
    z_all: Tensor,
    layer: int,
    lmax: int,
    focus_dim: int,
    config: _GemmConfig,
    *,
    final: bool,
    apply_alpha: bool,
) -> None:
    bm, bn, bk, warps, stages = config
    n_focus, n_edge = u.shape[:2]
    width = int(w1[0].shape[-1])
    parity = width != 2 * lmax * focus_dim
    tiles = (2 if parity else 1) * triton.cdiv(width, bn)
    wrap_triton(_stack_fp16x3_m1_kernel)[(triton.cdiv(n_edge, bm) * tiles, n_focus)](
        u,
        *w1,
        sig,
        alpha,
        out,
        z_all,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        PARITY=parity,
        HAS_GATE=not final,
        V_EDGE_MAJOR=final,
        SAVE_Z=not final,
        APPLY_ALPHA=apply_alpha,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=warps,
        num_stages=stages,
    )


def _launch_bwd(
    gz: Tensor,
    res: Tensor,
    wt: tuple[Tensor, Tensor],
    alpha: Tensor,
    gu: Tensor,
    layer: int,
    lmax: int,
    focus_dim: int,
    config: _GemmConfig,
    *,
    final: bool,
    apply_alpha: bool,
    is_m1: bool,
) -> None:
    bm, bn, bk, warps, stages = config
    n_focus, n_edge = gu.shape[:2]
    width = int(wt[0].shape[-1])
    parity = is_m1 and width != 2 * lmax * focus_dim
    tiles = (2 if parity else 1) * triton.cdiv(width, bn)
    wrap_triton(_stack_fp16x3_bwd_kernel)[(triton.cdiv(n_edge, bm) * tiles, n_focus)](
        gz,
        res,
        *wt,
        alpha,
        gu,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        IS_M1=is_m1,
        PARITY=parity,
        G_EDGE_MAJOR=final,
        RES_IS_GZ=final,
        FOLD_ALPHA=apply_alpha,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=warps,
        num_stages=stages,
    )


def _mixing_stack_fp16x3_impl(
    u0: Tensor,
    alpha: Tensor,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[Tensor, Tensor]:
    if not supports_tensor(u0):
        return _mixing_stack_reference(
            u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha
        )[:2]
    n_focus, n_edge, row = u0.shape
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    m0_config, m1_config, _, _ = _validated_configs(w1_all, focus_dim, lmax)
    n_gated = gw_all.shape[0]
    z_all = torch.empty(
        (n_gated, n_focus, n_edge, row), device=u0.device, dtype=u0.dtype
    )
    x_local = torch.empty((n_edge, n_focus, row), device=u0.device, dtype=u0.dtype)
    if has_no_edges(n_edge):
        return x_local, z_all

    w0 = _split_fp16(w0_all)
    w1 = _split_fp16(w1_all)
    gate = gate_config(focus_dim, lmax)
    sig = torch.empty(
        (n_focus, n_edge, lmax * focus_dim), device=u0.device, dtype=torch.float32
    )
    u = u0
    for layer in range(n_gated):
        out = torch.empty_like(u)
        _launch_m0(
            u,
            w0,
            u,
            z_all,
            layer,
            lmax,
            focus_dim,
            m0_config,
            final=False,
            apply_alpha=False,
        )
        _launch_gate(u, z_all, gw_all, out, sig, layer, lmax, focus_dim, gate)
        _launch_m1(
            u,
            w1,
            sig,
            u,
            out,
            z_all,
            layer,
            lmax,
            focus_dim,
            m1_config,
            final=False,
            apply_alpha=False,
        )
        u = out

    # The final layer writes edge-major output directly.
    _launch_m0(
        u,
        w0,
        alpha,
        x_local,
        n_gated,
        lmax,
        focus_dim,
        m0_config,
        final=True,
        apply_alpha=apply_alpha,
    )
    _launch_m1(
        u,
        w1,
        sig,
        alpha,
        x_local,
        u,
        n_gated,
        lmax,
        focus_dim,
        m1_config,
        final=True,
        apply_alpha=apply_alpha,
    )
    return x_local, z_all


def _mixing_stack_fp16x3_bwd_impl(
    grad_out: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    alpha: Tensor,
    w0t_all: Tensor,
    w1t_all: Tensor,
    gw_all: Tensor,
    gwt_all: Tensor,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[Tensor, Tensor]:
    if not supports_tensor(grad_out):
        return _mixing_stack_backward_reference(
            grad_out,
            x_local,
            z_all,
            None,
            alpha,
            w0t_all,
            w1t_all,
            gw_all,
            gwt_all,
            None,
            None,
            lmax,
            focus_dim,
            apply_alpha,
        )
    n_gated, n_focus, n_edge, row = z_all.shape
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    _, _, bwd0, bwd1 = _validated_configs(w1t_all, focus_dim, lmax)
    device, dtype = grad_out.device, grad_out.dtype
    grad_alpha = torch.empty((n_edge, n_focus), device=device, dtype=dtype)
    g_cur = torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
    if has_no_edges(n_edge):
        return g_cur, grad_alpha
    w0t = _split_fp16(w0t_all)
    w1t = _split_fp16(w1t_all)
    point_schedule = _point_backward_schedule(focus_dim, lmax)

    def launch_bwd_gemms(
        gz: Tensor, res: Tensor, gu: Tensor, layer: int, *, final: bool
    ) -> None:
        for is_m1, weight, config in ((False, w0t, bwd0), (True, w1t, bwd1)):
            _launch_bwd(
                gz,
                res,
                weight,
                alpha,
                gu,
                layer,
                lmax,
                focus_dim,
                config,
                final=final,
                apply_alpha=final and apply_alpha,
                is_m1=is_m1,
            )

    launch_bwd_gemms(grad_out, grad_out, g_cur, n_gated, final=True)
    if apply_alpha:
        _launch_grad_alpha(grad_out, x_local, alpha, grad_alpha, lmax, focus_dim)

    # === Gated layers in reverse; scratch buffers are reused across layers ===
    # Parameter cotangents are outside the inference-only contract. Keeping the
    # scratch as base tensors also gives Inductor functionalization direct
    # mutation targets instead of view-valued output buffers.
    gate_width = lmax * focus_dim
    sig = torch.empty((n_focus, n_edge, gate_width), device=device, dtype=torch.float32)
    gz = torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
    use_bmm = focus_dim >= GATE_BMM_MIN_FOCUS_DIM
    glogit = (
        torch.empty((n_focus, n_edge, gate_width), device=device, dtype=torch.float32)
        if use_bmm
        else sig
    )
    for layer in range(n_gated - 1, -1, -1):
        _launch_stack_point_backward(
            g_cur,
            z_all,
            gw_all,
            gwt_all,
            sig,
            gz,
            glogit,
            n_edge,
            layer,
            lmax=lmax,
            focus_dim=focus_dim,
            n_focus=n_focus,
            use_bmm=use_bmm,
            schedule=point_schedule,
        )
        if use_bmm:
            # Gate-logit contraction back to the scalar rows via cuBLAS.
            gz[:, :, :focus_dim] += torch.bmm(glogit, gwt_all[layer])
        g_next = torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
        launch_bwd_gemms(gz, g_cur, g_next, layer, final=False)
        g_cur = g_next
    return g_cur, grad_alpha


# ======================================================================
# Functional triton_op + fake + autograd registration
# ======================================================================
_mixing_stack_fp16x3_op = torch.library.triton_op(
    "sezm_triton::so2_mixing_stack_fp16x3", mutates_args=()
)(_mixing_stack_fp16x3_impl)
_mixing_stack_fp16x3_bwd_op = torch.library.triton_op(
    "sezm_triton::so2_mixing_stack_fp16x3_bwd", mutates_args=()
)(_mixing_stack_fp16x3_bwd_impl)


@_mixing_stack_fp16x3_op.register_fake
def _(u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha):
    n_focus, n_edge, row = u0.shape
    return (
        u0.new_empty((n_edge, n_focus, row)),
        u0.new_empty((gw_all.shape[0], n_focus, n_edge, row)),
    )


@_mixing_stack_fp16x3_bwd_op.register_fake
def _(
    grad_out,
    x_local,
    z_all,
    alpha,
    w0t_all,
    w1t_all,
    gw_all,
    gwt_all,
    lmax,
    focus_dim,
    apply_alpha,
):
    _, n_focus, n_edge, row = z_all.shape
    return (
        z_all.new_empty((n_focus, n_edge, row)),
        z_all.new_empty((n_edge, n_focus)),
    )


def _setup_context(ctx, inputs, output):
    u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha = inputs
    x_local, z_all = output
    ctx.mark_non_differentiable(z_all)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(alpha, x_local, z_all, w0_all, w1_all, gw_all)
    ctx.lmax = lmax
    ctx.focus_dim = focus_dim
    ctx.apply_alpha = apply_alpha


def _backward(ctx, grad_out, grad_z_unused):
    alpha, x_local, z_all, w0_all, w1_all, gw_all = ctx.saved_tensors
    grad_u0, grad_alpha = _mixing_stack_fp16x3_bwd_op(
        grad_out.contiguous(),
        x_local,
        z_all,
        alpha,
        w0_all.transpose(2, 3).contiguous(),
        w1_all.transpose(2, 3).contiguous(),
        gw_all,
        gw_all.transpose(2, 3).contiguous(),
        ctx.lmax,
        ctx.focus_dim,
        ctx.apply_alpha,
    )
    return (
        grad_u0,
        grad_alpha if ctx.apply_alpha else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_mixing_stack_fp16x3_op.register_autograd(_backward, setup_context=_setup_context)


def mixing_stack_fp16x3(
    u0: Tensor,
    alpha: Tensor,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[Tensor, Tensor]:
    """Run the SO(2) mixing stack through the fp16x3 tensor-core operator.

    The backward computes input and optional competition-weight gradients.

    Parameters
    ----------
    u0 : Tensor
        Focus-major stack input with shape (n_focus, n_edge, row), where
        ``row = (3 * lmax + 1) * focus_dim``.
    alpha : Tensor
        Cross-focus competition weight with shape (n_edge, n_focus).
    w0_all : Tensor
        Stacked ``m = 0`` block weights with shape
        (n_layers, n_focus, M0, M0), (in, out) convention.
    w1_all : Tensor
        Stacked ``|m| = 1`` block weights with shape
        (n_layers, n_focus, M1, M1).
    gw_all : Tensor
        Stacked gate projections with shape
        (n_layers - 1, n_focus, focus_dim, lmax * focus_dim).
    lmax : int
        Maximum spherical harmonic degree.
    focus_dim : int
        Per-focus channel width ``Cf``.
    apply_alpha : bool
        Whether the competition weight is folded into the final store.

    Returns
    -------
    tuple[Tensor, Tensor]
        The edge-major local features with shape (n_edge, n_focus, row) and
        the stacked gated-layer pre-activations with shape
        (n_layers - 1, n_focus, n_edge, row).
    """
    return _mixing_stack_fp16x3_op(
        u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha
    )
