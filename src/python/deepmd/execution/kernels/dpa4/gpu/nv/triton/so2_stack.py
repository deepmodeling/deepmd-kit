# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202, RUF005
"""FP32 SO(2) mixing stack with residual gates and focus competition.

A gated layer computes m = 0 first, optionally fusing the scalar gate.
The |m| = 1 multiplication applies the same gate to both signs. The final
identity layer adds the residual and writes edge-major local features.
The stack also returns saved pre-activations and the final layer input.
The inference-only fp16x3 stack omits the last tensor.

Forward and first backward have ATen fallbacks. Replaying the training
backward for second derivatives requires Triton on a supported NVIDIA GPU.
"""

from __future__ import (
    annotations,
)

from typing import (
    NamedTuple,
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
    _apply_gate,
    _gate_values,
    _launch_gate,
    _launch_stack_point_backward,
    _point_backward,
    _point_backward_schedule,
    _stack_point_bwd_reference,
    gated_activation_second_order,
)
from .second_order import (
    accumulate,
)
from .tile_configs import (
    GATE_BMM_MIN_FOCUS_DIM,
    gate_config,
    stack_fp32_configs,
    stack_m0_gate_config,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _stack_m0_masks(
        mm, n_mask, k0, offs_k, M0: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        """Keep row and column masks broadcastable on aligned reductions."""
        if M0 % BLOCK_K == 0:
            return mm, n_mask[None, :]
        else:
            km = (k0 + offs_k) < M0
            return mm & km[None, :], km[:, None] & n_mask[None, :]

    @triton.jit
    def _stack_gemm_m0_kernel(
        u_ptr,  # (F, E, ROW) layer input
        w0_ptr,  # (NL, F, M0, M0) stacked weights, layer selected by ``layer``
        alpha_ptr,  # (E, F) competition weight (identity epilogue only)
        v_ptr,  # z_all stack (gated) or the final output (identity epilogue)
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        FINAL: tl.constexpr,
        APPLY_ALPHA: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """``m = 0`` block GEMM ``z = u[:, :M0] @ W0`` with an optional epilogue.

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
        a_ptrs = u_row[:, None] + offs_k[None, :]
        w_ptrs = (
            w0_ptr
            + (layer * n_focus + fid) * M0 * M0
            + offs_k[:, None] * M0
            + offs_n[None, :]
        )
        for k0 in range(0, M0, BLOCK_K):
            am, wm = _stack_m0_masks(mm, n_mask, k0, offs_k, M0, BLOCK_K)
            a = tl.load(a_ptrs, mask=am, other=0.0)
            w = tl.load(w_ptrs, mask=wm, other=0.0)
            acc = tl.dot(a, w, acc, input_precision="ieee")
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K * M0

        if FINAL:
            u_t = tl.load(
                u_row[:, None] + offs_n[None, :], mask=mm & n_mask[None, :], other=0.0
            )
            acc = acc + u_t
            if APPLY_ALPHA:
                alpha = tl.load(
                    alpha_ptr + offs_m * n_focus + fid, mask=m_mask, other=0.0
                )
                acc = acc * alpha[:, None]
            v_row = v_ptr + fid * ROW + offs_m * (n_focus * ROW)
            tl.store(v_row[:, None] + offs_n[None, :], acc, mask=mm & n_mask[None, :])
        else:
            z_row = v_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
            tl.store(z_row[:, None] + offs_n[None, :], acc, mask=mm & n_mask[None, :])

    @triton.jit
    def _stack_gemm_m0_gate_kernel(
        u_ptr,  # (F, E, ROW) layer input
        w0_ptr,  # (NL, F, M0, M0) stacked m = 0 weights
        gw_ptr,  # (NL, F, CF, L*CF) stacked gate projections
        v_ptr,  # (F, E, ROW) layer output
        z_ptr,  # (NL, F, E, ROW) saved raw pre-activation
        sig_ptr,  # (F, E, L*CF) gate sigmoid output
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused gated ``m = 0`` GEMM, sigmoid projection and residual epilogue.

        One program owns every ``CF``-wide degree group for an edge tile.  The
        scalar pre-activation therefore remains available for the gate dots,
        eliminating the full ``m = 0`` readback and output round trip of the
        separate gate kernel while preserving ``z`` for the force backward.
        """
        M0: tl.constexpr = (L + 1) * CF
        LG: tl.constexpr = L * CF
        ROW: tl.constexpr = (3 * L + 1) * CF
        CP: tl.constexpr = triton.next_power_of_2(CF)

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = tl.arange(0, CP)
        c_mask = nc < CF
        cm = mm & c_mask[None, :]
        offs_k = tl.arange(0, BLOCK_K)

        u_row = u_ptr + fid * n_edge * ROW + offs_m * ROW
        weight_base = w0_ptr + (layer * n_focus + fid) * M0 * M0
        accs = ()
        for _ in tl.static_range(L + 1):
            accs = accs + (tl.zeros((BLOCK_M, CP), dtype=tl.float32),)
        for k_base in range(0, M0, BLOCK_K):
            k = k_base + offs_k
            k_mask = k < M0
            a = tl.load(
                u_row[:, None] + k[None, :],
                mask=mm & k_mask[None, :],
                other=0.0,
            )
            next_accs = ()
            for group in tl.static_range(L + 1):
                w = tl.load(
                    weight_base + k[:, None] * M0 + (group * CF + nc)[None, :],
                    mask=k_mask[:, None] & c_mask[None, :],
                    other=0.0,
                )
                next_accs = next_accs + (
                    tl.dot(a, w, accs[group], input_precision="ieee"),
                )
            accs = next_accs

        z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
        v_row = v_ptr + fid * n_edge * ROW + offs_m * ROW
        sig_row = sig_ptr + (fid * n_edge + offs_m) * LG
        # The activation and its pullback use the same stored pre-activation.
        z_s = accs[0].to(z_ptr.dtype.element_ty).to(tl.float32)
        u_s = tl.load(u_row[:, None] + nc[None, :], mask=cm, other=0.0)
        tl.store(z_row[:, None] + nc[None, :], z_s, mask=cm)
        tl.store(v_row[:, None] + nc[None, :], u_s + z_s * tl.sigmoid(z_s), mask=cm)

        weight_gate_base = gw_ptr + (layer * n_focus + fid) * CF * LG
        wm = c_mask[:, None] & c_mask[None, :]
        for group in tl.static_range(L):
            z_group = accs[group + 1].to(z_ptr.dtype.element_ty).to(tl.float32)
            gw = tl.load(
                weight_gate_base + nc[:, None] * LG + (group * CF + nc)[None, :],
                mask=wm,
                other=0.0,
            ).to(tl.float32)
            sig = tl.sigmoid(tl.dot(z_s, gw, input_precision="ieee"))
            col = (group + 1) * CF + nc
            u_group = tl.load(u_row[:, None] + col[None, :], mask=cm, other=0.0)
            tl.store(z_row[:, None] + col[None, :], z_group, mask=cm)
            tl.store(
                v_row[:, None] + col[None, :],
                u_group + z_group * sig,
                mask=cm,
            )
            tl.store(sig_row[:, None] + (group * CF + nc)[None, :], sig, mask=cm)

    @triton.jit
    def _stack_gemm_m1_kernel(
        u_ptr,
        w1_ptr,  # (NL, F, M1, M1) stacked weights, layer selected by ``layer``
        sig_ptr,
        alpha_ptr,
        v_ptr,
        z_ptr,  # z_all stack, layer selected by ``layer``
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        FINAL: tl.constexpr,
        APPLY_ALPHA: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PARITY: tl.constexpr = False,
    ):
        """``|m| = 1`` block GEMM with the gate / residual / alpha epilogue fused."""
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
        a_ptrs = u_row[:, None] + (M0 + sign * M1 + offs_k)[None, :]
        w_ptrs = (
            w1_ptr
            + (layer * n_focus + fid) * M1 * M1
            + offs_k[:, None] * M1
            + offs_n[None, :]
        )
        for k0 in range(0, M1, BLOCK_K):
            km = (k0 + offs_k) < M1
            a = tl.load(a_ptrs, mask=mm & km[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=km[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a, w, acc, input_precision="ieee")
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K * M1

        if not FINAL:
            acc = acc.to(z_ptr.dtype.element_ty).to(tl.float32)
            z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
            tl.store(
                z_row[:, None] + (M0 + out_n)[None, :], acc, mask=mm & n_mask[None, :]
            )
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
        if FINAL:
            v_row = v_ptr + fid * ROW + offs_m * (n_focus * ROW)
        else:
            v_row = v_ptr + fid * n_edge * ROW + offs_m * ROW
        tl.store(v_row[:, None] + (M0 + out_n)[None, :], acc, mask=mm & n_mask[None, :])

    @triton.jit
    def _traversal_block(
        grad_row,
        input_row,
        weight,
        em,
        offs_n,
        n_mask,
        WIDTH: tl.constexpr,
        NEED_ALPHA: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Multiply one gradient block by W transpose and optionally recover u @ W."""
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_E, BLOCK_N), dtype=tl.float32)
        y_acc = tl.zeros((BLOCK_E, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, WIDTH, BLOCK_K):
            k = k0 + offs_k
            k_mask = k < WIDTH
            a = tl.load(
                grad_row[:, None] + k[None, :], mask=em & k_mask[None, :], other=0.0
            )
            w = tl.load(
                weight + k[:, None] * WIDTH + offs_n[None, :],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if a.dtype == tl.float32:
                acc = tl.dot(a, w, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, w, acc)
            if NEED_ALPHA:
                # The forward product reads the same transposed weights at mirrored offsets.
                u = tl.load(
                    input_row[:, None] + k[None, :],
                    mask=em & k_mask[None, :],
                    other=0.0,
                )
                wf = tl.load(
                    weight + offs_n[:, None] * WIDTH + k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                if u.dtype == tl.float32:
                    y_acc = tl.dot(u, tl.trans(wf), y_acc, input_precision="ieee")
                else:
                    y_acc = tl.dot(u, tl.trans(wf), y_acc)
        return acc, y_acc

    @triton.jit
    def _stack_train_traversal_kernel(
        go_ptr,  # (E, F, ROW) edge-major output cotangent
        z_ptr,  # (NL, F, E, ROW) stacked pre-activations
        uf_ptr,  # (F, E, ROW) final identity layer input
        alpha_ptr,  # (E, F) focus competition weight
        w0t_ptr,  # (NL+1, F, M0, M0) transposed block weights
        w1t_ptr,  # (NL+1, F, M1, M1) transposed block weights
        gw_ptr,  # (NL, F, CF, L*CF) gate projections
        gzup_ptr,  # (NL, F, E, ROW) upstream pre-activation gradient, optional
        guup_ptr,  # (F, E, ROW) upstream final-activation gradient, optional
        gu0_ptr,  # out (F, E, ROW) input gradient; doubles as the running head
        ga_ptr,  # out (E, F) competition gradient
        gz_all_ptr,  # out (NL, F, E, ROW) pre-activation gradients
        gq_all_ptr,  # out (NL, F, E, L*CF) gate-logit gradients
        u_all_ptr,  # out (NL - 1, F, E, ROW) recovered intermediate inputs
        up_all_ptr,  # out (NL, F, E, ROW) per-layer upstream, written when KEEP
        n_edge,
        NL: tl.constexpr,
        L: tl.constexpr,
        CF: tl.constexpr,
        APPLY_ALPHA: tl.constexpr,
        NEED_ALPHA: tl.constexpr,
        HAS_GZUP: tl.constexpr,
        HAS_GUUP: tl.constexpr,
        KEEP: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Whole-stack training backward in one launch.

        One program walks every gated layer for a block of edges. The running
        gradient lives in the ``gu0`` output surface and each layer's
        pre-activation gradient in its ``gz_all`` slice, so the inter-layer
        traffic is block-local and served by the L2 cache; nothing returns to
        the host between layers. The weight gradients are *not* reduced here:
        the traversal stores the per-edge cotangent surfaces they contract
        against, and cuBLAS performs the edge reduction afterwards.

        Phases per layer, matching the multi-kernel formulation exactly:

        1. Pointwise backward of the gated activation (gate sigmoids
           recomputed from the scalar rows), producing ``gz``/``gq`` and the
           recovered input ``u_l = u_{l+1} - act(z_l)``.
        2. Residual contraction ``g += gz @ W^T`` over both block-diagonal
           halves, tiled over the output columns.
        """
        M0: tl.constexpr = (L + 1) * CF
        M1: tl.constexpr = 2 * L * CF
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF
        CP: tl.constexpr = triton.next_power_of_2(CF)
        NT0: tl.constexpr = (M0 + BLOCK_N - 1) // BLOCK_N
        NT1: tl.constexpr = (M1 + BLOCK_N - 1) // BLOCK_N

        pid_e = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)

        offs_e = (pid_e * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
        e_mask = offs_e < n_edge
        em = e_mask[:, None]
        nc = tl.arange(0, CP)
        cm = em & (nc < CF)[None, :]
        wm = ((nc < CF)[:, None]) & ((nc < CF)[None, :])

        go_row = go_ptr + offs_e * (n_focus * ROW) + fid * ROW
        gu_row = gu0_ptr + fid * n_edge * ROW + offs_e * ROW
        uf_row = uf_ptr + fid * n_edge * ROW + offs_e * ROW
        if APPLY_ALPHA:
            av = tl.load(alpha_ptr + offs_e * n_focus + fid, mask=e_mask, other=0.0).to(
                tl.float32
            )

        # === Final identity layer: g = go + go @ W^T, alpha folded on the
        # fly; the competition gradient reduces go against the recomputed
        # unscaled output in the same column sweep. ===
        ga_acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        w_base0 = w0t_ptr + (NL * n_focus + fid) * M0 * M0
        w_base1 = w1t_ptr + (NL * n_focus + fid) * M1 * M1
        for pid_n in tl.static_range(NT0 + NT1):
            if pid_n < NT0:
                offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                n_mask = offs_n < M0
                col = offs_n
            else:
                offs_n = (pid_n - NT0) * BLOCK_N + tl.arange(0, BLOCK_N)
                n_mask = offs_n < M1
                col = M0 + offs_n
            if pid_n < NT0:
                acc, y_acc = _traversal_block(
                    go_row,
                    uf_row,
                    w_base0,
                    em,
                    offs_n,
                    n_mask,
                    M0,
                    NEED_ALPHA,
                    BLOCK_E,
                    BLOCK_N,
                    BLOCK_K,
                )
            else:
                acc, y_acc = _traversal_block(
                    go_row + M0,
                    uf_row + M0,
                    w_base1,
                    em,
                    offs_n,
                    n_mask,
                    M1,
                    NEED_ALPHA,
                    BLOCK_E,
                    BLOCK_N,
                    BLOCK_K,
                )
            go_tile = tl.load(
                go_row[:, None] + col[None, :], mask=em & n_mask[None, :], other=0.0
            ).to(tl.float32)
            if NEED_ALPHA:
                u_tile = tl.load(
                    uf_row[:, None] + col[None, :],
                    mask=em & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                ga_acc += tl.sum(
                    tl.where(n_mask[None, :], go_tile * (u_tile + y_acc), 0.0), 1
                )
            g_tile = go_tile + acc
            if APPLY_ALPHA:
                g_tile = g_tile * av[:, None]
            if HAS_GUUP:
                guup_row = guup_ptr + fid * n_edge * ROW + offs_e * ROW
                g_tile += tl.load(
                    guup_row[:, None] + col[None, :],
                    mask=em & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            tl.store(gu_row[:, None] + col[None, :], g_tile, mask=em & n_mask[None, :])
        if NEED_ALPHA:
            tl.store(ga_ptr + offs_e * n_focus + fid, ga_acc, mask=e_mask)
        # Gate groups read the preceding column tiles across warp boundaries.
        tl.debug_barrier()

        # === Gated layers, last to first ===
        for step in tl.static_range(NL):
            layer = NL - 1 - step
            z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_e * ROW
            gz_row = gz_all_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_e * ROW
            gq_row = gq_all_ptr + (layer * n_focus + fid) * n_edge * LG + offs_e * LG
            # The original input is saved, so only layers 1 through NL - 1
            # need storage for a recovered activation.
            if step < NL - 1:
                ul_row = (
                    u_all_ptr
                    + ((layer - 1) * n_focus + fid) * n_edge * ROW
                    + offs_e * ROW
                )
                if step == 0:
                    un_row = uf_row
                else:
                    un_row = (
                        u_all_ptr
                        + (layer * n_focus + fid) * n_edge * ROW
                        + offs_e * ROW
                    )
            if HAS_GZUP:
                gzup_row = (
                    gzup_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_e * ROW
                )

            # --- Phase 1: pointwise backward, gate dot in registers ---
            if KEEP:
                up_row = (
                    up_all_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_e * ROW
                )
            z_s = tl.load(z_row[:, None] + nc[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            g_s = tl.load(gu_row[:, None] + nc[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            if KEEP:
                tl.store(up_row[:, None] + nc[None, :], g_s, mask=cm)
            s0 = tl.sigmoid(z_s)
            gz_s = g_s * s0 * (1.0 + z_s * (1.0 - s0))
            if step < NL - 1:
                un_s = tl.load(un_row[:, None] + nc[None, :], mask=cm, other=0.0)
                tl.store(ul_row[:, None] + nc[None, :], un_s - z_s * s0, mask=cm)

            for grp in tl.static_range(L):
                gw_g = tl.load(
                    gw_ptr
                    + (layer * n_focus + fid) * CF * LG
                    + nc[:, None] * LG
                    + (grp * CF + nc)[None, :],
                    mask=wm,
                    other=0.0,
                ).to(tl.float32)
                sig_g = tl.sigmoid(tl.dot(z_s, gw_g, input_precision="ieee"))
                r0 = (1 + grp) * CF
                rn = ((L + 1) + grp) * CF
                rp = ((2 * L + 1) + grp) * CF
                gr0 = tl.load(
                    gu_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                grn = tl.load(
                    gu_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                grp_v = tl.load(
                    gu_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                if KEEP:
                    tl.store(up_row[:, None] + (r0 + nc)[None, :], gr0, mask=cm)
                    tl.store(up_row[:, None] + (rn + nc)[None, :], grn, mask=cm)
                    tl.store(up_row[:, None] + (rp + nc)[None, :], grp_v, mask=cm)
                zr0 = tl.load(
                    z_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                zrn = tl.load(
                    z_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                zrp = tl.load(
                    z_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                gz_r0 = gr0 * sig_g
                gz_rn = grn * sig_g
                gz_rp = grp_v * sig_g
                if HAS_GZUP:
                    gz_r0 += tl.load(
                        gzup_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0
                    ).to(tl.float32)
                    gz_rn += tl.load(
                        gzup_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0
                    ).to(tl.float32)
                    gz_rp += tl.load(
                        gzup_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0
                    ).to(tl.float32)
                tl.store(gz_row[:, None] + (r0 + nc)[None, :], gz_r0, mask=cm)
                tl.store(gz_row[:, None] + (rn + nc)[None, :], gz_rn, mask=cm)
                tl.store(gz_row[:, None] + (rp + nc)[None, :], gz_rp, mask=cm)
                if step < NL - 1:
                    # Recover the gated rows of the layer input.
                    un_r0 = tl.load(
                        un_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0
                    )
                    un_rn = tl.load(
                        un_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0
                    )
                    un_rp = tl.load(
                        un_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0
                    )
                    tl.store(
                        ul_row[:, None] + (r0 + nc)[None, :],
                        un_r0 - zr0 * sig_g,
                        mask=cm,
                    )
                    tl.store(
                        ul_row[:, None] + (rn + nc)[None, :],
                        un_rn - zrn * sig_g,
                        mask=cm,
                    )
                    tl.store(
                        ul_row[:, None] + (rp + nc)[None, :],
                        un_rp - zrp * sig_g,
                        mask=cm,
                    )
                # Gate-logit gradient and its register-dot fold onto the
                # scalar rows.
                g_logit = (gr0 * zr0 + grn * zrn + grp_v * zrp) * sig_g * (1.0 - sig_g)
                tl.store(gq_row[:, None] + (grp * CF + nc)[None, :], g_logit, mask=cm)
                gz_s = tl.dot(g_logit, tl.trans(gw_g), gz_s, input_precision="ieee")
            if HAS_GZUP:
                gz_s += tl.load(gzup_row[:, None] + nc[None, :], mask=cm, other=0.0).to(
                    tl.float32
                )
            tl.store(gz_row[:, None] + nc[None, :], gz_s, mask=cm)
            # Phase 2 re-reads the surface phase 1 just stored through
            # differently shaped pointers; the fence forbids the compiler
            # from reordering those accesses across the phase boundary.
            tl.debug_barrier()

            # --- Phase 2: g += gz @ W^T over both block-diagonal halves ---
            wl_base0 = w0t_ptr + (layer * n_focus + fid) * M0 * M0
            wl_base1 = w1t_ptr + (layer * n_focus + fid) * M1 * M1
            for pid_n in tl.static_range(NT0 + NT1):
                if pid_n < NT0:
                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    n_mask = offs_n < M0
                    col = offs_n
                else:
                    offs_n = (pid_n - NT0) * BLOCK_N + tl.arange(0, BLOCK_N)
                    n_mask = offs_n < M1
                    col = M0 + offs_n
                if pid_n < NT0:
                    acc, _ = _traversal_block(
                        gz_row,
                        uf_row,
                        wl_base0,
                        em,
                        offs_n,
                        n_mask,
                        M0,
                        False,
                        BLOCK_E,
                        BLOCK_N,
                        BLOCK_K,
                    )
                else:
                    acc, _ = _traversal_block(
                        gz_row + M0,
                        uf_row,
                        wl_base1,
                        em,
                        offs_n,
                        n_mask,
                        M1,
                        False,
                        BLOCK_E,
                        BLOCK_N,
                        BLOCK_K,
                    )
                g_prev = tl.load(
                    gu_row[:, None] + col[None, :],
                    mask=em & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    gu_row[:, None] + col[None, :],
                    g_prev + acc,
                    mask=em & n_mask[None, :],
                )
            # The next layer's pointwise phase reads the head just updated.
            tl.debug_barrier()

    @triton.jit
    def _stack_gemm_bwd_kernel(
        gz_ptr,  # (F, E, ROW), or the raw upstream gradient when FOLD_ALPHA
        res_ptr,  # (F, E, ROW) residual gradient source; unread if FOLD_ALPHA
        w0t_ptr,  # (NL, F, M0, M0) stacked transposed weights
        w1t_ptr,  # (NL, F, M1, M1) stacked transposed weights
        alpha_ptr,
        gu_ptr,  # (F, E, ROW) layer-input gradient
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        FINAL: tl.constexpr,
        FOLD_ALPHA: tl.constexpr,  # gz = g * alpha on the fly; residual == gz
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PARITY: tl.constexpr = False,
    ):
        """Backward block GEMM ``g_u = residual + gz @ W^T`` over both blocks.

        The upstream gradient is edge-major only on the final layer, where
        the residual uses the same gradient, optionally weighted by alpha.
        A separate residual is always focus-major. Strides are
        derived in-kernel on int64 offsets (see ``_stack_gemm_m0_kernel``).
        """
        M0: tl.constexpr = (L + 1) * CF
        M1: tl.constexpr = (1 if PARITY else 2) * L * CF
        ROW: tl.constexpr = (3 * L + 1) * CF
        NT0: tl.constexpr = (M0 + BLOCK_N - 1) // BLOCK_N
        NT_HALF: tl.constexpr = (M1 + BLOCK_N - 1) // BLOCK_N
        NT1: tl.constexpr = (2 if PARITY else 1) * NT_HALF
        NT: tl.constexpr = NT0 + NT1

        pid = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)
        pid_m = pid // NT
        pid_n = pid % NT

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        offs_k = tl.arange(0, BLOCK_K)

        if FINAL:
            gz_row = gz_ptr + fid * ROW + offs_m * (n_focus * ROW)
        else:
            gz_row = gz_ptr + fid * n_edge * ROW + offs_m * ROW
        gu_row = gu_ptr + fid * n_edge * ROW + offs_m * ROW
        if FOLD_ALPHA:
            alpha = tl.load(alpha_ptr + offs_m * n_focus + fid, mask=m_mask, other=0.0)

        if pid_n < NT0:
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < M0
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            a_ptrs = gz_row[:, None] + offs_k[None, :]
            w_ptrs = (
                w0t_ptr
                + (layer * n_focus + fid) * M0 * M0
                + offs_k[:, None] * M0
                + offs_n[None, :]
            )
            for k0 in range(0, M0, BLOCK_K):
                am, wm = _stack_m0_masks(mm, n_mask, k0, offs_k, M0, BLOCK_K)
                a = tl.load(a_ptrs, mask=am, other=0.0)
                if FOLD_ALPHA:
                    a = a * alpha[:, None]
                w = tl.load(w_ptrs, mask=wm, other=0.0)
                acc = tl.dot(a, w, acc, input_precision="ieee")
                a_ptrs += BLOCK_K
                w_ptrs += BLOCK_K * M0
            col0 = offs_n
            col_mask = n_mask
        else:
            sign = (pid_n - NT0) // NT_HALF if PARITY else 0
            offs_n = ((pid_n - NT0) % NT_HALF) * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < M1
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            a_ptrs = gz_row[:, None] + (M0 + sign * M1 + offs_k)[None, :]
            w_ptrs = (
                w1t_ptr
                + (layer * n_focus + fid) * M1 * M1
                + offs_k[:, None] * M1
                + offs_n[None, :]
            )
            for k0 in range(0, M1, BLOCK_K):
                km = (k0 + offs_k) < M1
                a = tl.load(a_ptrs, mask=mm & km[None, :], other=0.0)
                if FOLD_ALPHA:
                    a = a * alpha[:, None]
                w = tl.load(w_ptrs, mask=km[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(a, w, acc, input_precision="ieee")
                a_ptrs += BLOCK_K
                w_ptrs += BLOCK_K * M1
            col0 = M0 + sign * M1 + offs_n
            col_mask = n_mask

        if FOLD_ALPHA:
            res = tl.load(
                gz_row[:, None] + col0[None, :], mask=mm & col_mask[None, :], other=0.0
            )
            res = res * alpha[:, None]
        elif FINAL:
            res = tl.load(
                gz_row[:, None] + col0[None, :], mask=mm & col_mask[None, :], other=0.0
            )
        else:
            res_row = res_ptr + fid * n_edge * ROW + offs_m * ROW
            res = tl.load(
                res_row[:, None] + col0[None, :], mask=mm & col_mask[None, :], other=0.0
            )
        tl.store(
            gu_row[:, None] + col0[None, :], acc + res, mask=mm & col_mask[None, :]
        )

    @triton.jit
    def _stack_grad_alpha_kernel(
        g_ptr,  # (E, F, ROW) edge-major upstream gradient
        out_ptr,  # (E, F, ROW) forward output
        alpha_ptr,  # (E, F)
        ga_ptr,  # (E, F)
        n_edge,
        L: tl.constexpr,
        CF: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Recover the competition gradient as ``sum(grad * out) / alpha``.

        Label smoothing keeps the final scale strictly positive. Products
        and partial sums can exceed the input range before cancellation.
        """
        ROW: tl.constexpr = (3 * L + 1) * CF
        CP: tl.constexpr = triton.next_power_of_2(CF)

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = tl.arange(0, CP)
        cm = mm & (nc < CF)[None, :]

        g_row = g_ptr + (offs_m * n_focus + fid) * ROW
        o_row = out_ptr + (offs_m * n_focus + fid) * ROW
        ga = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for r in tl.static_range(3 * L + 1):
            g_r = tl.load(g_row[:, None] + (r * CF + nc)[None, :], mask=cm, other=0.0)
            o_r = tl.load(o_row[:, None] + (r * CF + nc)[None, :], mask=cm, other=0.0)
            ga += tl.sum(g_r.to(tl.float32) * o_r.to(tl.float32), axis=1)
        alpha = tl.load(alpha_ptr + offs_m * n_focus + fid, mask=m_mask, other=1.0)
        tl.store(
            ga_ptr + offs_m * n_focus + fid,
            ga / alpha,
            mask=m_mask,
        )


def _order_bmm(value: Tensor, weight: Tensor) -> Tensor:
    """Contract the order stripes against either a dense or shared weight."""
    if value.shape[-1] == weight.shape[-2]:
        return torch.bmm(value, weight)
    focus, edges, _ = value.shape
    width = weight.shape[-2]
    return torch.bmm(value.reshape(focus, 2 * edges, width), weight).reshape(
        focus, edges, 2 * weight.shape[-1]
    )


def _order_weight_grad(
    transposed_input: Tensor,
    grad: Tensor,
    *,
    out: Tensor | None = None,
    width: int | None = None,
) -> Tensor:
    """Sum both component contractions for a shared order weight."""
    width = out.shape[-2] if out is not None else width
    if width == transposed_input.shape[-2]:
        return torch.bmm(transposed_input, grad, out=out)
    result = torch.bmm(transposed_input[:, :width], grad[:, :, :width])
    result = result + torch.bmm(transposed_input[:, width:], grad[:, :, width:])
    if out is not None:
        out.copy_(result)
        return out
    return result


def _mixing_stack_reference(
    u0: Tensor,
    alpha: Tensor,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Eager ground truth for ``so2_mixing_stack``.

    Returns the edge-major output ``(E, F, ROW)``, the stacked gated-layer
    pre-activations ``(n_gated, F, E, ROW)``, and the input of the final
    identity layer ``(F, E, ROW)``, from which the backward recovers every
    gated layer's input.
    """
    n_focus, n_edge, row = u0.shape
    m0 = (lmax + 1) * focus_dim
    n_gated = gw_all.shape[0]
    u = u0
    z_saved = []
    for layer in range(n_gated):
        z0 = torch.bmm(u[:, :, :m0], w0_all[layer])
        z1 = _order_bmm(u[:, :, m0:], w1_all[layer])
        z_saved.append(torch.cat([z0, z1], dim=-1))
        u = u + _apply_gate(
            z_saved[-1], *_gate_values(z0[:, :, :focus_dim], gw_all[layer])
        )
    u_final = u if n_gated else u.clone()
    out = u.clone()
    out[:, :, :m0] += torch.bmm(u[:, :, :m0], w0_all[n_gated])
    out[:, :, m0:] += _order_bmm(u[:, :, m0:], w1_all[n_gated])
    if apply_alpha:
        out = out * alpha.transpose(0, 1).unsqueeze(-1).to(out.dtype)
    x_local = out.permute(1, 0, 2).contiguous()
    z_all = (
        torch.stack(z_saved) if n_gated > 0 else u0.new_empty(0, n_focus, n_edge, row)
    )
    return x_local, z_all, u_final


def _mixing_stack_backward_reference(
    grad_out: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor | None,
    alpha: Tensor,
    w0t_all: Tensor,
    w1t_all: Tensor,
    gw_all: Tensor,
    gwt_all: Tensor,
    grad_z_upstream: Tensor | None,
    grad_u_upstream: Tensor | None,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
    *,
    u0: Tensor | None = None,
) -> tuple[Tensor, ...]:
    """Differentiate the stack using the saved pre-activations.

    Inference needs just the input and competition gradients. Training
    supplies both endpoint activations to recover the intermediates and
    contract the three groups of parameter gradients.
    """
    n_gated = gw_all.shape[0]
    m0 = (lmax + 1) * focus_dim
    grad_w0_layers: list[Tensor] = []
    grad_w1_layers: list[Tensor] = []
    grad_gw_layers: list[Tensor] = []
    g_edge = grad_out  # (E, F, ROW)
    if apply_alpha:
        # The contraction is accumulated before dividing by the positive
        # competition scale. Only the final gradient uses the input dtype.
        accumulator = torch.promote_types(g_edge.dtype, torch.float32)
        grad_alpha = ((g_edge.to(accumulator) * x_local).sum(dim=-1) / alpha).to(
            g_edge.dtype
        )
        g_edge = g_edge * alpha.unsqueeze(-1).to(g_edge.dtype)
    else:
        grad_alpha = torch.zeros_like(alpha)
    g = g_edge.permute(1, 0, 2)  # (F, E, ROW)
    g_cur = g.clone()
    g_cur[:, :, :m0] += torch.bmm(g[:, :, :m0], w0t_all[n_gated])
    g_cur[:, :, m0:] += _order_bmm(g[:, :, m0:], w1t_all[n_gated])
    if grad_u_upstream is not None:
        g_cur = g_cur + grad_u_upstream
    if u0 is not None:
        assert u_final is not None
        grad_w0_layers.append(
            torch.bmm(u_final[:, :, :m0].transpose(1, 2), g[:, :, :m0])
        )
        grad_w1_layers.append(
            _order_weight_grad(
                u_final[:, :, m0:].transpose(1, 2),
                g[:, :, m0:],
                width=w1t_all.shape[-1],
            )
        )
    u_next = u_final
    for layer in range(n_gated - 1, -1, -1):
        z = z_all[layer]
        gates = _gate_values(z[:, :, :focus_dim], gw_all[layer])
        gz, g_logit = _stack_point_bwd_reference(g_cur, z, gwt_all[layer], *gates)
        if grad_z_upstream is not None:
            gz = gz + grad_z_upstream[layer]
        gz0, gz1 = gz[:, :, :m0], gz[:, :, m0:]
        if u0 is not None:
            u_next = u_next - _apply_gate(z, *gates) if layer else u0
            grad_w0_layers.append(torch.bmm(u_next[:, :, :m0].transpose(1, 2), gz0))
            grad_w1_layers.append(
                _order_weight_grad(
                    u_next[:, :, m0:].transpose(1, 2), gz1, width=w1t_all.shape[-1]
                )
            )
            grad_gw_layers.append(
                torch.bmm(z[:, :, :focus_dim].transpose(1, 2), g_logit)
            )
        g_cur = g_cur + torch.cat(
            [torch.bmm(gz0, w0t_all[layer]), _order_bmm(gz1, w1t_all[layer])], dim=-1
        )
    if u0 is None:
        return g_cur, grad_alpha
    return (
        g_cur,
        grad_alpha,
        torch.stack(grad_w0_layers[::-1]),
        torch.stack(grad_w1_layers[::-1]),
        torch.stack(grad_gw_layers[::-1])
        if grad_gw_layers
        else torch.empty_like(gw_all),
    )


# The working-set limit applies to one layer across all focus streams.
_SINGLE_LAUNCH_MAX_SURFACE = 48 * 1024 * 1024


def _single_launch_traversal(
    z_all: Tensor, w1t_all: Tensor, lmax: int, focus_dim: int
) -> bool:
    """Use the whole-stack kernel for narrow channels and dense order blocks."""
    if (
        z_all.shape[0] == 0
        or focus_dim >= GATE_BMM_MIN_FOCUS_DIM
        or w1t_all.shape[-1] != 2 * lmax * focus_dim
    ):
        return False
    n_focus, n_edge, row = z_all.shape[1:]
    surface = n_focus * n_edge * row * z_all.element_size()
    return surface <= _SINGLE_LAUNCH_MAX_SURFACE


def _stack_weight_gradients(
    grad_out: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    state: _StackBackwardState,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
    u0: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Contract the traversal surfaces into the stacked weight gradients.

    Every gated layer contributes ``u_l^T gz_l`` per block half and
    ``s_l^T gq_l`` for the gate projection; batching the layers into single
    cuBLAS calls keeps the launch count independent of the depth. The final
    identity layer contracts the stack input against the scaled output
    cotangent and occupies the last slot. The bottom layer contracts against
    the original stack input.

    Parameters
    ----------
    grad_out : Tensor
        Edge-major output cotangent, with shape ``(E, F, ROW)``.
    z_all : Tensor
        Stacked pre-activations, with shape ``(NL, F, E, ROW)``.
    u_final : Tensor
        Input of the final identity layer, with shape ``(F, E, ROW)``.
    alpha : Tensor
        Focus competition weight, with shape ``(E, F)``.
    state : _StackBackwardState
        Surfaces retained by the traversal.
    lmax : int
        Maximum degree.
    focus_dim : int
        Per-focus channel width.
    apply_alpha : bool
        Whether the forward scaled its output by the competition weight.
    u0 : Tensor
        Saved input of the first gated layer, with shape (F, E, ROW).

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Stacked gradients of ``(w0_all, w1_all, gw_all)``.
    """
    n_gated, n_focus, n_edge, row = z_all.shape
    m0 = (int(lmax) + 1) * int(focus_dim)
    m1 = row - m0
    dtype = grad_out.dtype
    scaled = grad_out * alpha.unsqueeze(-1).to(dtype) if apply_alpha else grad_out
    grad_final = scaled.permute(1, 0, 2).contiguous()

    gq_flat = state.grad_logit.reshape(
        n_gated * n_focus, n_edge, state.grad_logit.shape[-1]
    )
    z_flat = z_all.reshape(n_gated * n_focus, n_edge, row)

    gw0 = torch.empty(
        (n_gated + 1, n_focus, m0, m0), device=grad_out.device, dtype=dtype
    )
    gw1 = torch.empty(
        (n_gated + 1, n_focus, m1, m1), device=grad_out.device, dtype=dtype
    )
    if n_gated > 1:
        count = (n_gated - 1) * n_focus
        u_flat = state.inputs.reshape(count, n_edge, row)
        gz_flat = state.grad_z[1:].reshape(count, n_edge, row)
        torch.bmm(
            u_flat[:, :, :m0].transpose(1, 2),
            gz_flat[:, :, :m0],
            out=gw0[1:n_gated].view(count, m0, m0),
        )
        _order_weight_grad(
            u_flat[:, :, m0:].transpose(1, 2),
            gz_flat[:, :, m0:],
            out=gw1[1:n_gated].view(count, m1, m1),
        )
    torch.bmm(
        u_final[:, :, :m0].transpose(1, 2), grad_final[:, :, :m0], out=gw0[n_gated]
    )
    _order_weight_grad(
        u_final[:, :, m0:].transpose(1, 2), grad_final[:, :, m0:], out=gw1[n_gated]
    )
    torch.bmm(
        u0[:, :, :m0].transpose(1, 2),
        state.grad_z[0][:, :, :m0],
        out=gw0[0],
    )
    _order_weight_grad(
        u0[:, :, m0:].transpose(1, 2),
        state.grad_z[0][:, :, m0:],
        out=gw1[0],
    )
    ggw = torch.bmm(z_flat[:, :, : int(focus_dim)].transpose(1, 2), gq_flat).view(
        n_gated, n_focus, int(focus_dim), -1
    )
    return gw0, gw1, ggw


def _stack_train_traversal(
    grad_out: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    w0t_all: Tensor,
    w1t_all: Tensor,
    gw_all: Tensor,
    grad_z_upstream: Tensor | None,
    grad_u_upstream: Tensor | None,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
    *,
    need_alpha: bool,
    keep: bool,
) -> tuple[Tensor, Tensor, _StackBackwardState]:
    """Run the whole-stack training backward as a single launch.

    Serves the narrow-channel regime (``Cf < GATE_BMM_MIN_FOCUS_DIM``), where
    the gate projection is a register dot. Returns the input and competition
    gradients together with the per-layer surfaces the weight gradients
    contract against; ``keep`` additionally retains the per-layer upstream
    gradients for the second order.
    """
    n_gated, n_focus, n_edge, row = z_all.shape
    device, dtype = grad_out.device, grad_out.dtype
    gate_width = lmax * focus_dim
    grad_u0 = torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
    grad_alpha = torch.empty((n_edge, n_focus), device=device, dtype=dtype)
    gz_all = torch.empty((n_gated, n_focus, n_edge, row), device=device, dtype=dtype)
    gq_all = torch.empty(
        (n_gated, n_focus, n_edge, gate_width), device=device, dtype=dtype
    )
    u_all = torch.empty((n_gated - 1, n_focus, n_edge, row), device=device, dtype=dtype)
    up_all = (
        torch.empty((n_gated, n_focus, n_edge, row), device=device, dtype=dtype)
        if keep
        else gz_all
    )
    block_e, block_n, block_k, warps, stages = 32, 64, 64, 8, 2
    wrap_triton(_stack_train_traversal_kernel)[(triton.cdiv(n_edge, block_e), n_focus)](
        grad_out,
        z_all,
        u_final,
        alpha,
        w0t_all,
        w1t_all,
        gw_all,
        grad_z_upstream.contiguous() if grad_z_upstream is not None else grad_out,
        grad_u_upstream.contiguous() if grad_u_upstream is not None else grad_out,
        grad_u0,
        grad_alpha,
        gz_all,
        gq_all,
        u_all,
        up_all,
        n_edge,
        NL=n_gated,
        L=int(lmax),
        CF=int(focus_dim),
        APPLY_ALPHA=bool(apply_alpha),
        NEED_ALPHA=bool(apply_alpha and need_alpha),
        HAS_GZUP=grad_z_upstream is not None,
        HAS_GUUP=grad_u_upstream is not None,
        KEEP=bool(keep),
        BLOCK_E=block_e,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return grad_u0, grad_alpha, _StackBackwardState(up_all, u_all, gz_all, gq_all)


_GemmConfig = tuple[int, int, int, int, int]


def _launch_m0_gate(
    u: Tensor,
    w0_all: Tensor,
    gw_all: Tensor,
    out: Tensor,
    z_all: Tensor,
    sig: Tensor,
    layer: int,
    lmax: int,
    focus_dim: int,
    config: tuple[int, int, int, int],
) -> None:
    """Fuse the scalar projection into the m = 0 matrix product."""
    bm, bk, warps, stages = config
    n_focus, n_edge = u.shape[:2]
    wrap_triton(_stack_gemm_m0_gate_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
        u,
        w0_all,
        gw_all,
        out,
        z_all,
        sig,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        BLOCK_M=bm,
        BLOCK_K=bk,
        num_warps=warps,
        num_stages=stages,
    )


def _launch_grad_alpha(
    grad_out: Tensor,
    x_local: Tensor,
    alpha: Tensor,
    grad_alpha: Tensor,
    lmax: int,
    focus_dim: int,
) -> None:
    """Recover the gradient of the positive competition scale from the output."""
    n_edge, n_focus = alpha.shape
    bm, warps, stages = gate_config(focus_dim, lmax)
    wrap_triton(_stack_grad_alpha_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
        grad_out,
        x_local,
        alpha,
        grad_alpha,
        n_edge,
        L=lmax,
        CF=focus_dim,
        BLOCK_M=bm,
        num_warps=warps,
        num_stages=stages,
    )


def _launch_m0(
    u: Tensor,
    w0: Tensor,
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
    wrap_triton(_stack_gemm_m0_kernel)[(triton.cdiv(n_edge, bm) * tiles, n_focus)](
        u,
        w0,
        alpha,
        out,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        FINAL=final,
        APPLY_ALPHA=apply_alpha,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=warps,
        num_stages=stages,
    )


def _launch_m1(
    u: Tensor,
    w1: Tensor,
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
    width = int(w1.shape[-1])
    parity = width != 2 * lmax * focus_dim
    tiles = (2 if parity else 1) * triton.cdiv(width, bn)
    wrap_triton(_stack_gemm_m1_kernel)[(triton.cdiv(n_edge, bm) * tiles, n_focus)](
        u,
        w1,
        sig,
        alpha,
        out,
        z_all,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        PARITY=parity,
        FINAL=final,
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
    w0t: Tensor,
    w1t: Tensor,
    alpha: Tensor,
    gu: Tensor,
    layer: int,
    lmax: int,
    focus_dim: int,
    config: _GemmConfig,
    *,
    final: bool,
    apply_alpha: bool,
) -> None:
    bm, bn, bk, warps, stages = config
    n_focus, n_edge = gu.shape[:2]
    width = int(w1t.shape[-1])
    parity = width != 2 * lmax * focus_dim
    tiles = (2 if parity else 1) * triton.cdiv(width, bn)
    tiles += triton.cdiv((lmax + 1) * focus_dim, bn)
    wrap_triton(_stack_gemm_bwd_kernel)[(triton.cdiv(n_edge, bm) * tiles, n_focus)](
        gz,
        res,
        w0t,
        w1t,
        alpha,
        gu,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        PARITY=parity,
        FINAL=final,
        FOLD_ALPHA=apply_alpha,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=warps,
        num_stages=stages,
    )


def _mixing_stack_impl(
    u0: Tensor,
    alpha: Tensor,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    if not supports_tensor(u0):
        return _mixing_stack_reference(
            u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha
        )
    n_focus, n_edge, row = u0.shape
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    n_gated = gw_all.shape[0]
    z_all = torch.empty(
        (n_gated, n_focus, n_edge, row), device=u0.device, dtype=u0.dtype
    )
    x_local = torch.empty((n_edge, n_focus, row), device=u0.device, dtype=u0.dtype)
    if has_no_edges(n_edge):
        return x_local, z_all, u0.clone()

    parity = w1_all.shape[-1] != 2 * lmax * focus_dim
    m0_config, m1_config, _ = stack_fp32_configs(focus_dim, lmax, parity)
    fused_gate = stack_m0_gate_config(focus_dim, lmax)
    gate = gate_config(focus_dim, lmax)
    sig = torch.empty(
        (n_focus, n_edge, lmax * focus_dim), device=u0.device, dtype=torch.float32
    )
    u = u0
    for layer in range(n_gated):
        out = torch.empty_like(u)
        if fused_gate is not None:
            _launch_m0_gate(
                u, w0_all, gw_all, out, z_all, sig, layer, lmax, focus_dim, fused_gate
            )
        else:
            _launch_m0(
                u,
                w0_all,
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
            w1_all,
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
        w0_all,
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
        w1_all,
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
    u_final = u if n_gated else u.clone()
    return x_local, z_all, u_final


class _StackBackwardState(NamedTuple):
    """Per-layer surfaces retained by a traversal for its own second order.

    The upstream, pre-activation and gate-logit gradients use the gated
    layer index. Only intermediate inputs are recovered. Layer i > 0
    reads inputs[i - 1], and layer zero uses the saved stack input.
    """

    upstream: Tensor
    inputs: Tensor
    grad_z: Tensor
    grad_logit: Tensor


def _stack_backward_traversal(
    grad_out: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    w0t_all: Tensor,
    w1t_all: Tensor,
    gw_all: Tensor,
    gwt_all: Tensor,
    grad_z_upstream: Tensor | None,
    grad_u_upstream: Tensor | None,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
    *,
    with_weights: bool,
    keep: bool,
    need_alpha: bool = True,
    need_logit: bool = True,
    u0: Tensor | None = None,
) -> tuple[
    Tensor, Tensor, tuple[Tensor, Tensor, Tensor] | None, _StackBackwardState | None
]:
    """Walk the stack backwards once, in fused kernels end to end.

    The traversal always produces the input and competition-weight gradients.
    ``with_weights`` additionally contracts the per-layer weight gradients
    (recovering each layer's input inside the pointwise kernel), and ``keep``
    retains the per-layer surfaces the second order linearizes around.
    ``need_alpha`` and ``need_logit`` let a replay skip the competition
    gradient and the gate-logit store when no consumer exists. The bottom
    layer always uses the original input for block-weight gradients.

    The pre-activations and the final activation are outputs of the forward,
    so a differentiation of the whole graph may send gradients back through
    those channels as well; they join the traversal at the point where the
    forward produced the corresponding tensor.
    """
    n_gated, n_focus, n_edge, row = z_all.shape
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    device, dtype = grad_out.device, grad_out.dtype

    parity = w1t_all.shape[-1] != 2 * lmax * focus_dim
    _, _, bwd_config = stack_fp32_configs(focus_dim, lmax, parity)
    m0 = (lmax + 1) * focus_dim
    point_schedule = _point_backward_schedule(
        focus_dim, lmax, train=with_weights or keep
    )
    grad_alpha = torch.empty((n_edge, n_focus), device=device, dtype=dtype)

    # === Final layer: g = gz + gz @ W^T with gz = grad [* alpha] on the fly ===
    upstream_all = (
        torch.empty((n_gated, n_focus, n_edge, row), device=device, dtype=dtype)
        if keep
        else None
    )
    g_cur = (
        upstream_all[n_gated - 1]
        if keep and n_gated > 0
        else torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
    )
    # Without weight gradients or saved per-layer state, the owned residual
    # buffer can also hold the next layer's gradient. The GEMM reads its matrix
    # input from the separate gz buffer; each output tile reads only its own
    # residual elements before overwriting them. Never alias gz or caller inputs.
    # Weight-gradient and second-order traversals retain their original buffers.
    g_spare = None
    if not keep and n_gated > 0:
        g_spare = (
            torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
            if with_weights
            else g_cur
        )
    _launch_bwd(
        grad_out,
        grad_out,
        w0t_all,
        w1t_all,
        alpha,
        g_cur,
        n_gated,
        lmax,
        focus_dim,
        bwd_config,
        final=True,
        apply_alpha=apply_alpha,
    )
    if apply_alpha and need_alpha:
        _launch_grad_alpha(grad_out, x_local, alpha, grad_alpha, lmax, focus_dim)
    if grad_u_upstream is not None:
        g_cur += grad_u_upstream

    weights: tuple[Tensor, Tensor, Tensor] | None = None
    if with_weights:
        # The weight gradients contract against the scaled cotangent in the
        # forward orientation ``z = u W``; the final identity layer occupies
        # the last slot.
        if apply_alpha:
            scaled = grad_out * alpha.unsqueeze(-1).to(dtype)
        else:
            scaled = grad_out
        grad_final = scaled.permute(1, 0, 2).contiguous()
        grad_w0_all = torch.empty(
            (n_gated + 1, n_focus, m0, m0), device=device, dtype=dtype
        )
        grad_w1_all = torch.empty(
            (n_gated + 1, n_focus, w1t_all.shape[-1], w1t_all.shape[-1]),
            device=device,
            dtype=dtype,
        )
        grad_gw_all = torch.empty(
            (n_gated, n_focus, focus_dim, lmax * focus_dim),
            device=device,
            dtype=dtype,
        )
        torch.bmm(
            u_final[:, :, :m0].transpose(1, 2),
            grad_final[:, :, :m0],
            out=grad_w0_all[n_gated],
        )
        _order_weight_grad(
            u_final[:, :, m0:].transpose(1, 2),
            grad_final[:, :, m0:],
            out=grad_w1_all[n_gated],
        )
        weights = (grad_w0_all, grad_w1_all, grad_gw_all)

    # === Gated layers in reverse ===
    # A second-order traversal retains the per-layer linearization surfaces.
    # Inference and first-order weight gradients consume each surface before
    # advancing to the next layer, so one scratch allocation serves the stack.
    gate_width = lmax * focus_dim
    sig = torch.empty((n_focus, n_edge, gate_width), device=device, dtype=torch.float32)
    grad_z_all = (
        torch.empty((n_gated, n_focus, n_edge, row), device=device, dtype=dtype)
        if keep
        else None
    )
    grad_z_scratch = (
        torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
        if not keep
        else None
    )
    use_bmm = focus_dim >= GATE_BMM_MIN_FOCUS_DIM
    store_logit = with_weights or use_bmm or (keep and need_logit)
    grad_logit_all = (
        torch.empty(
            (n_gated if store_logit else 0, n_focus, n_edge, gate_width),
            device=device,
            dtype=dtype,
        )
        if keep
        else None
    )
    grad_logit_scratch = (
        torch.empty((n_focus, n_edge, gate_width), device=device, dtype=dtype)
        if store_logit and not keep
        else None
    )
    if with_weights:
        assert u0 is not None
    recover = with_weights or keep
    inputs_all = (
        torch.empty(
            (max(n_gated - 1, 0), n_focus, n_edge, row), device=device, dtype=dtype
        )
        if keep
        else None
    )
    u_next = u_final
    for layer in range(n_gated - 1, -1, -1):
        if keep:
            assert grad_z_all is not None
            gz = grad_z_all[layer]
        else:
            assert grad_z_scratch is not None
            gz = grad_z_scratch
        if store_logit:
            if keep:
                assert grad_logit_all is not None
                glogit = grad_logit_all[layer]
            else:
                assert grad_logit_scratch is not None
                glogit = grad_logit_scratch
        else:
            glogit = sig
        if layer == 0:
            u_layer = None
        elif keep:
            u_layer = inputs_all[layer - 1]
        elif recover:
            u_layer = torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
        else:
            u_layer = None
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
            layer_output=u_next if u_layer is not None else None,
            layer_input=u_layer,
            store_logit=store_logit,
        )
        if use_bmm:
            # Gate-logit contraction back to the scalar rows via cuBLAS.
            gz[:, :, :focus_dim] += torch.bmm(glogit.to(gz.dtype), gwt_all[layer])

        if grad_z_upstream is not None:
            gz += grad_z_upstream[layer]
        if with_weights:
            u_in = u0 if layer == 0 else u_layer
            torch.bmm(
                u_in[:, :, :m0].transpose(1, 2),
                gz[:, :, :m0],
                out=grad_w0_all[layer],
            )
            _order_weight_grad(
                u_in[:, :, m0:].transpose(1, 2),
                gz[:, :, m0:],
                out=grad_w1_all[layer],
            )
            torch.bmm(
                z_all[layer][:, :, :focus_dim].transpose(1, 2),
                glogit,
                out=grad_gw_all[layer],
            )
        if keep:
            g_next = (
                upstream_all[layer - 1]
                if layer > 0
                else torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
            )
        else:
            assert g_spare is not None
            g_next = g_spare
        _launch_bwd(
            gz,
            g_cur,
            w0t_all,
            w1t_all,
            gz,
            g_next,
            layer,
            lmax,
            focus_dim,
            bwd_config,
            final=False,
            apply_alpha=False,
        )
        if recover:
            u_next = u_layer
        if not keep:
            g_spare = g_cur
        g_cur = g_next
    state = None
    if keep:
        assert upstream_all is not None
        assert inputs_all is not None
        assert grad_z_all is not None
        assert grad_logit_all is not None
        state = _StackBackwardState(
            upstream_all, inputs_all, grad_z_all, grad_logit_all
        )
    return g_cur, grad_alpha, weights, state


def _mixing_stack_bwd_impl(
    grad_out: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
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
    n_focus, n_edge, row = z_all.shape[1:]
    if has_no_edges(n_edge):
        return (
            torch.empty(
                (n_focus, n_edge, row), device=grad_out.device, dtype=grad_out.dtype
            ),
            torch.empty(
                (n_edge, n_focus), device=grad_out.device, dtype=grad_out.dtype
            ),
        )
    grad_u0, grad_alpha, _, _ = _stack_backward_traversal(
        grad_out,
        x_local,
        z_all,
        u_final,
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
        with_weights=False,
        keep=False,
    )
    return grad_u0, grad_alpha


def _mixing_stack_train_bwd_impl(
    grad_out: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    w0t_all: Tensor,
    w1t_all: Tensor,
    gw_all: Tensor,
    gwt_all: Tensor,
    u0: Tensor,
    grad_z_upstream: Tensor | None,
    grad_u_upstream: Tensor | None,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Stack backward with parameter gradients, for the training path.

    Identical traversal to the inference backward, additionally contracting
    the per-layer block-weight and gate-projection gradients against the
    layer inputs, and accepting the gradients a differentiation of the whole
    graph sends back through the pre-activation and final-activation outputs.
    Kept separate from the inference operator so that a frozen model never
    pays for gradients it discards.

    Layer inputs above the bottom exist only as values recovered from the
    forward output, whose error is the accumulated forward rounding. The
    bottom layer's input is the operator operand ``u0`` itself, so its weight
    gradients contract against the exact value.

    Second derivatives replay this traversal to recover the linearization
    points without retaining edge-sized buffers between differentiations.
    """
    if not supports_tensor(grad_out):
        return _mixing_stack_backward_reference(
            grad_out,
            x_local,
            z_all,
            u_final,
            alpha,
            w0t_all,
            w1t_all,
            gw_all,
            gwt_all,
            grad_z_upstream,
            grad_u_upstream,
            lmax,
            focus_dim,
            apply_alpha,
            u0=u0,
        )
    n_gated, n_focus, n_edge, row = z_all.shape
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    device, dtype = grad_out.device, grad_out.dtype
    if has_no_edges(n_edge):
        m0 = (lmax + 1) * focus_dim
        m1 = w1t_all.shape[-1]
        return (
            torch.empty((n_focus, n_edge, row), device=device, dtype=dtype),
            torch.empty((n_edge, n_focus), device=device, dtype=dtype),
            torch.zeros((n_gated + 1, n_focus, m0, m0), device=device, dtype=dtype),
            torch.zeros((n_gated + 1, n_focus, m1, m1), device=device, dtype=dtype),
            torch.zeros(
                (n_gated, n_focus, focus_dim, lmax * focus_dim),
                device=device,
                dtype=dtype,
            ),
        )
    if _single_launch_traversal(z_all, w1t_all, lmax, focus_dim):
        grad_u0, grad_alpha, state = _stack_train_traversal(
            grad_out,
            z_all,
            u_final,
            alpha,
            w0t_all,
            w1t_all,
            gw_all,
            grad_z_upstream,
            grad_u_upstream,
            lmax,
            focus_dim,
            apply_alpha,
            need_alpha=True,
            keep=False,
        )
        gw0, gw1, ggw = _stack_weight_gradients(
            grad_out, z_all, u_final, alpha, state, lmax, focus_dim, apply_alpha, u0
        )
        return grad_u0, grad_alpha, gw0, gw1, ggw
    grad_u0, grad_alpha, weights, _ = _stack_backward_traversal(
        grad_out,
        x_local,
        z_all,
        u_final,
        alpha,
        w0t_all,
        w1t_all,
        gw_all,
        gwt_all,
        grad_z_upstream,
        grad_u_upstream,
        lmax,
        focus_dim,
        apply_alpha,
        with_weights=True,
        keep=False,
        u0=u0,
    )
    return grad_u0, grad_alpha, *weights


_mixing_stack_op = torch.library.triton_op(
    "sezm_triton::so2_mixing_stack", mutates_args=()
)(_mixing_stack_impl)
_mixing_stack_bwd_op = torch.library.triton_op(
    "sezm_triton::so2_mixing_stack_bwd", mutates_args=()
)(_mixing_stack_bwd_impl)
# Atomic rather than inlined: letting the compiler inline this traversal has
# been observed to mis-size its inter-kernel buffers under dynamic shapes when
# several differently shaped convolutions share one graph.
_mixing_stack_train_bwd_op = torch.library.custom_op(
    "sezm_triton::so2_mixing_stack_train_bwd",
    _mixing_stack_train_bwd_impl,
    mutates_args=(),
)


@_mixing_stack_op.register_fake
def _(u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha):
    n_focus, n_edge, row = u0.shape
    return (
        u0.new_empty((n_edge, n_focus, row)),
        u0.new_empty((gw_all.shape[0], n_focus, n_edge, row)),
        u0.new_empty((n_focus, n_edge, row)),
    )


@_mixing_stack_bwd_op.register_fake
def _(
    grad_out,
    x_local,
    z_all,
    u_final,
    alpha,
    w0t_all,
    w1t_all,
    gw_all,
    gwt_all,
    lmax,
    focus_dim,
    apply_alpha,
):
    n_focus, n_edge, row = z_all.shape[1:]
    return (
        z_all.new_empty((n_focus, n_edge, row)),
        z_all.new_empty((n_edge, n_focus)),
    )


@_mixing_stack_train_bwd_op.register_fake
def _(
    grad_out,
    x_local,
    z_all,
    u_final,
    alpha,
    w0t_all,
    w1t_all,
    gw_all,
    gwt_all,
    u0,
    grad_z_upstream,
    grad_u_upstream,
    lmax,
    focus_dim,
    apply_alpha,
):
    n_gated, n_focus, n_edge, row = z_all.shape
    m0 = (lmax + 1) * focus_dim
    m1 = w1t_all.shape[-1]
    return (
        z_all.new_empty((n_focus, n_edge, row)),
        z_all.new_empty((n_edge, n_focus)),
        z_all.new_empty((n_gated + 1, n_focus, m0, m0)),
        z_all.new_empty((n_gated + 1, n_focus, m1, m1)),
        z_all.new_empty((n_gated, n_focus, focus_dim, lmax * focus_dim)),
    )


def _mixing_stack_train_second_order(
    h_u0: Tensor | None,
    h_alpha: Tensor | None,
    h_w0: Tensor | None,
    h_w1: Tensor | None,
    h_gw: Tensor | None,
    grad_out: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    w0t_all: Tensor,
    w1t_all: Tensor,
    gw_all: Tensor,
    gwt_all: Tensor,
    u0: Tensor,
    grad_z_upstream: Tensor | None,
    grad_u_upstream: Tensor | None,
    lmax: int,
    focus_dim: int,
    apply_alpha: bool,
) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
]:
    r"""Differentiate the training backward with respect to its own inputs.

    The first order walks the stack from the last gated layer to the first,

    .. math::

        \bar g_l = \bar g_{l+1} + P_l(\bar g_{l+1}, z_l, G_l)\,W_l^{\mathsf T},
        \qquad
        \bar W_l = u_l^{\mathsf T} \bar z_l, \quad
        \bar G_l = s_l^{\mathsf T} \bar q_l, \quad
        u_l = u_{l+1} - \mathrm{act}(z_l),

    and is linear in :math:`\bar g`. Its adjoint therefore walks the layers in
    the opposite direction. At layer :math:`l`, with :math:`h_l` the cotangent
    of :math:`\bar g_l` and :math:`h_{W_l}, h_{G_l}` the cotangents of the
    weight gradients, the cotangents of the pointwise outputs are

    .. math::

        h_{\bar z_l} = h_l W_l + u_l\,h_{W_l}, \qquad
        h_{\bar q_l} = s_l\,h_{G_l},

    which the fused second order of the gated activation converts into the
    adjoint increment of :math:`h_{l+1}` and the gradients with respect to
    :math:`z_l` and :math:`G_l`. Two further routes close the system: the
    residual contraction contributes :math:`\bar z_l^{\mathsf T} h_l` to the
    (transposed) weight, and the recovered layer inputs carry the cotangent

    .. math::

        h_{u_l} = h_{u_{l-1}} + \bar z_l\,h_{W_l}^{\mathsf T},

    whose route through the recovery ``u_l = u_{l+1} - act(z_l)`` subtracts the
    activation's own vector-Jacobian product from the pre-activation gradient.
    The head of the adjoint unwinds the final identity layer and the
    competition scale exactly as the first order applied them.

    Parameters
    ----------
    h_u0, h_alpha, h_w0, h_w1, h_gw : Tensor or None
        Cotangents of the operator's five outputs.
    grad_out : Tensor
        Edge-major output cotangent the first order was called with.
    x_local : Tensor
        Edge-major stack output (read only through the replayed traversal).
    z_all : Tensor
        Stacked pre-activations, with shape ``(NL, F, E, ROW)``.
    u_final : Tensor
        Input of the final identity layer, with shape ``(F, E, ROW)``.
    alpha : Tensor
        Focus competition weight, with shape ``(E, F)``.
    w0t_all, w1t_all : Tensor
        Stacked transposed block weights, as the operator receives them.
    gw_all, gwt_all : Tensor
        Stacked gate projections and their transposes.
    u0 : Tensor
        Stack input, with shape ``(F, E, ROW)``. The bottom
        layer's weight gradients linearize around this exact value rather
        than the recovered one, and the corresponding input cotangent leaves
        through the ``u0`` slot instead of entering the recovery chain.
    lmax : int
        Maximum degree.
    focus_dim : int
        Per-focus channel width.
    apply_alpha : bool
        Whether the forward scaled its output by the competition weight.

    Returns
    -------
    tuple
        Gradients with respect to ``(grad_out, z_all, u_final, alpha,
        w0t_all, w1t_all, gw_all, u0, grad_z_upstream, grad_u_upstream)``.
        The alpha and the two upstream slots are zero-length
        sentinels when the scale was never applied or the corresponding
        operand was absent; operator schemas carry no optional returns, so
        the autograd wrapper restores the None semantics.
        The upstream gradients enter the first order additively, so their
        cotangents are exactly the pre-activation cotangent of the matching
        layer and the head of the adjoint before the identity layer unwinds.
    """
    n_gated, n_focus, n_edge, row = z_all.shape
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    m0 = (lmax + 1) * focus_dim
    dtype = grad_out.dtype
    use_bmm = focus_dim >= GATE_BMM_MIN_FOCUS_DIM
    # Views in the forward orientation ``z = u W``.
    w0_all = w0t_all.transpose(2, 3)
    w1_all = w1t_all.transpose(2, 3)

    # === Replay the first-order traversal for its linearization points ===
    if not _single_launch_traversal(z_all, w1t_all, lmax, focus_dim):
        _, _, _, state = _stack_backward_traversal(
            grad_out,
            x_local,
            z_all,
            u_final,
            alpha,
            w0t_all,
            w1t_all,
            gw_all,
            gwt_all,
            grad_z_upstream,
            grad_u_upstream,
            lmax,
            focus_dim,
            apply_alpha,
            with_weights=False,
            keep=True,
            need_alpha=False,
            need_logit=use_bmm or h_gw is not None,
            u0=u0,
        )
    else:
        _, _, state = _stack_train_traversal(
            grad_out,
            z_all,
            u_final,
            alpha,
            w0t_all,
            w1t_all,
            gw_all,
            grad_z_upstream,
            grad_u_upstream,
            lmax,
            focus_dim,
            apply_alpha,
            need_alpha=False,
            keep=True,
        )
    if apply_alpha:
        scaled = grad_out * alpha.unsqueeze(-1).to(dtype)
    else:
        scaled = grad_out
    grad_final = scaled.permute(1, 0, 2).contiguous()

    h = (
        h_u0.contiguous()
        if h_u0 is not None
        else torch.zeros((n_focus, n_edge, row), device=grad_out.device, dtype=dtype)
    )
    hu: Tensor | None = None
    # Contiguous allocations: the operator contract promises contiguous
    # gradients whatever the (possibly folded, strided) operand layouts.
    grad_z_out = z_all.new_empty(z_all.shape)
    grad_gw_out = gw_all.new_zeros(gw_all.shape)
    grad_w0t_out = w0t_all.new_empty(w0t_all.shape)
    grad_w1t_out = w1t_all.new_empty(w1t_all.shape)
    grad_gz_up = (
        z_all.new_empty(z_all.shape)
        if grad_z_upstream is not None
        else grad_out.new_empty(0)
    )

    # === Adjoint traversal, first gated layer to last ===
    grad_u0_in: Tensor | None = None
    for layer in range(n_gated):
        gz = state.grad_z[layer]
        # Layer zero uses the saved input. Other layers use recovered activations.
        exact_bottom = layer == 0
        u_layer = u0 if exact_bottom else state.inputs[layer - 1]
        z_layer = z_all[layer]
        s_layer = z_layer[:, :, :focus_dim]
        gw = gw_all[layer]
        gwt = gwt_all[layer]

        # Cotangent of the pre-activation gradient: the residual contraction
        # plus the weight-gradient route through the recovered input.
        hgz0 = torch.bmm(h[:, :, :m0], w0_all[layer])
        hgz1 = _order_bmm(h[:, :, m0:], w1_all[layer])
        if h_w0 is not None:
            hgz0 = hgz0 + torch.bmm(u_layer[:, :, :m0], h_w0[layer])
        if h_w1 is not None:
            hgz1 = hgz1 + _order_bmm(u_layer[:, :, m0:], h_w1[layer])
        hgz = torch.cat([hgz0, hgz1], dim=-1)
        if grad_z_upstream is not None:
            # The upstream pre-activation gradient joined ``gz`` additively,
            # so its cotangent is the pre-activation cotangent itself.
            grad_gz_up[layer] = hgz

        # Cotangent of the gate-logit gradient.
        hgq = torch.bmm(s_layer, h_gw[layer]) if h_gw is not None else None
        if use_bmm:
            # The first order contracted the logit gradient onto the scalars
            # outside the pointwise kernel; its adjoint and its weight route
            # are therefore supplied here rather than inside the second-order
            # kernel.
            hgq = accumulate(hgq, torch.bmm(hgz[:, :, :focus_dim], gw))
            grad_gw_out[layer] += torch.bmm(
                hgz[:, :, :focus_dim].transpose(1, 2), state.grad_logit[layer].to(dtype)
            )

        # The residual contraction's weight route, against the pre-update h.
        torch.bmm(gz[:, :, :m0].transpose(1, 2), h[:, :, :m0], out=grad_w0t_out[layer])
        _order_weight_grad(
            gz[:, :, m0:].transpose(1, 2), h[:, :, m0:], out=grad_w1t_out[layer]
        )

        h_next, _, dgw = gated_activation_second_order(
            hgz,
            hgq,
            state.upstream[layer],
            z_layer,
            gw,
            gwt,
            lmax,
            focus_dim,
            use_bmm,
            out_z=grad_z_out[layer],
            add_to=h,
        )
        grad_gw_out[layer] += dgw
        if h_gw is not None:
            # The gate-projection gradient also reads the scalar rows directly.
            grad_z_out[layer, :, :, :focus_dim] += torch.bmm(
                state.grad_logit[layer].to(dtype), h_gw[layer].transpose(1, 2)
            )

        # Cotangent of the layer input, and its route through the recovery
        # back onto the pre-activation and the gate projection. The exact
        # bottom input is an operand of the operator rather than a function
        # of the traversal, so its cotangent leaves directly.
        if h_w0 is not None or h_w1 is not None:
            src0 = (
                torch.bmm(gz[:, :, :m0], h_w0[layer].transpose(1, 2))
                if h_w0 is not None
                else torch.zeros_like(gz[:, :, :m0])
            )
            src1 = (
                _order_bmm(gz[:, :, m0:], h_w1[layer].transpose(1, 2))
                if h_w1 is not None
                else torch.zeros_like(gz[:, :, m0:])
            )
            src = torch.cat([src0, src1], dim=-1)
            if exact_bottom:
                grad_u0_in = src
            else:
                hu = accumulate(hu, src)
        if hu is not None:
            gz_hu, gq_hu = _point_backward(
                hu,
                z_layer,
                gw,
                gwt,
                lmax,
                focus_dim,
                use_bmm=use_bmm,
                schedule=_point_backward_schedule(focus_dim, lmax, train=True),
            )
            grad_z_out[layer] -= gz_hu
            grad_gw_out[layer] -= torch.bmm(s_layer.transpose(1, 2), gq_hu.to(dtype))

        h = h_next

    # The upstream final-activation gradient joined the head additively.
    grad_gu_up = h.clone() if grad_u_upstream is not None else grad_out.new_empty(0)

    # === Final identity layer and the competition scale ===
    h_gbar = h + torch.cat(
        [
            torch.bmm(h[:, :, :m0], w0_all[n_gated]),
            _order_bmm(h[:, :, m0:], w1_all[n_gated]),
        ],
        dim=-1,
    )
    torch.bmm(
        grad_final[:, :, :m0].transpose(1, 2),
        h[:, :, :m0],
        out=grad_w0t_out[n_gated],
    )
    _order_weight_grad(
        grad_final[:, :, m0:].transpose(1, 2),
        h[:, :, m0:],
        out=grad_w1t_out[n_gated],
    )
    if h_w0 is not None or h_w1 is not None:
        if h_w0 is not None:
            h_gbar[:, :, :m0] += torch.bmm(u_final[:, :, :m0], h_w0[n_gated])
        if h_w1 is not None:
            h_gbar[:, :, m0:] += _order_bmm(u_final[:, :, m0:], h_w1[n_gated])
        src0 = (
            torch.bmm(grad_final[:, :, :m0], h_w0[n_gated].transpose(1, 2))
            if h_w0 is not None
            else torch.zeros_like(grad_final[:, :, :m0])
        )
        src1 = (
            _order_bmm(grad_final[:, :, m0:], h_w1[n_gated].transpose(1, 2))
            if h_w1 is not None
            else torch.zeros_like(grad_final[:, :, m0:])
        )
        hu = accumulate(hu, torch.cat([src0, src1], dim=-1))

    grad_grad_out: Tensor | None = None
    if apply_alpha and h_alpha is not None:
        # ``grad_alpha`` contracted the raw cotangent against the unscaled
        # output; both factors receive its cotangent in turn.
        y_fm = u_final + torch.cat(
            [
                torch.bmm(u_final[:, :, :m0], w0_all[n_gated]),
                _order_bmm(u_final[:, :, m0:], w1_all[n_gated]),
            ],
            dim=-1,
        )
        grad_grad_out = h_alpha.unsqueeze(-1).to(dtype) * y_fm.permute(1, 0, 2)
        v = (h_alpha.unsqueeze(-1).to(dtype) * grad_out).permute(1, 0, 2).contiguous()
        hu = accumulate(
            hu,
            v
            + torch.cat(
                [
                    torch.bmm(v[:, :, :m0], w0t_all[n_gated]),
                    _order_bmm(v[:, :, m0:], w1t_all[n_gated]),
                ],
                dim=-1,
            ),
        )
        grad_w0t_out[n_gated] += torch.bmm(
            v[:, :, :m0].transpose(1, 2), u_final[:, :, :m0]
        )
        grad_w1t_out[n_gated] += _order_weight_grad(
            v[:, :, m0:].transpose(1, 2), u_final[:, :, m0:], width=w1t_all.shape[-1]
        )

    grad_u_final = (
        hu
        if hu is not None
        else torch.zeros((n_focus, n_edge, row), device=grad_out.device, dtype=dtype)
    )
    if apply_alpha:
        term = h_gbar.permute(1, 0, 2) * alpha.unsqueeze(-1).to(dtype)
        grad_grad_out = accumulate(grad_grad_out, term)
        grad_alpha_in = (h_gbar.permute(1, 0, 2) * grad_out).sum(dim=-1)
    else:
        grad_grad_out = accumulate(grad_grad_out, h_gbar.permute(1, 0, 2))
        grad_alpha_in = grad_out.new_empty(0)
    if grad_u0_in is None:
        grad_u0_in = torch.zeros_like(u0)
    return (
        grad_grad_out.contiguous(),
        grad_z_out,
        grad_u_final,
        grad_alpha_in,
        grad_w0t_out,
        grad_w1t_out,
        grad_gw_out,
        grad_u0_in,
        grad_gz_up,
        grad_gu_up,
    )


def _mixing_stack_train_bwd_setup_context(ctx, inputs, output):
    (
        grad_out,
        x_local,
        z_all,
        u_final,
        alpha,
        w0t_all,
        w1t_all,
        gw_all,
        gwt_all,
        u0,
        grad_z_upstream,
        grad_u_upstream,
        lmax,
        focus_dim,
        apply_alpha,
    ) = inputs
    ctx.save_for_backward(
        grad_out,
        x_local,
        z_all,
        u_final,
        alpha,
        w0t_all,
        w1t_all,
        gw_all,
        gwt_all,
        u0,
        grad_z_upstream,
        grad_u_upstream,
    )
    # A force loss sends a cotangent only through the input gradient; the
    # parameter-gradient outputs feed the optimizer. Their cotangents must
    # stay ``None`` -- materialized zeros would both hide the force regime
    # from the second-order dispatch and drag the full input-recovery
    # adjoint through zero contributions.
    ctx.set_materialize_grads(False)
    ctx.lmax = lmax
    ctx.focus_dim = focus_dim
    ctx.apply_alpha = apply_alpha


_mixing_stack_train_bwd2_op = torch.library.custom_op(
    "sezm_triton::so2_mixing_stack_train_bwd2",
    _mixing_stack_train_second_order,
    mutates_args=(),
)


@_mixing_stack_train_bwd2_op.register_fake
def _(
    h_u0,
    h_alpha,
    h_w0,
    h_w1,
    h_gw,
    grad_out,
    x_local,
    z_all,
    u_final,
    alpha,
    w0t_all,
    w1t_all,
    gw_all,
    gwt_all,
    u0,
    grad_z_upstream,
    grad_u_upstream,
    lmax,
    focus_dim,
    apply_alpha,
):
    # Contiguous allocations throughout: the implementations return
    # contiguous gradients regardless of the (possibly folded, strided)
    # operand layouts, and the compiled graph asserts the fake strides.
    return (
        grad_out.new_empty(grad_out.shape),
        z_all.new_empty(z_all.shape),
        u_final.new_empty(u_final.shape),
        alpha.new_empty(alpha.shape) if apply_alpha else grad_out.new_empty(0),
        w0t_all.new_empty(w0t_all.shape),
        w1t_all.new_empty(w1t_all.shape),
        gw_all.new_empty(gw_all.shape),
        torch.empty_like(u0),
        (
            z_all.new_empty(z_all.shape)
            if grad_z_upstream is not None
            else grad_out.new_empty(0)
        ),
        (
            u_final.new_empty(u_final.shape)
            if grad_u_upstream is not None
            else grad_out.new_empty(0)
        ),
    )


def _mixing_stack_train_bwd_backward(ctx, *grads: Tensor | None):
    """Second order of the training backward.

    Reached only by a force loss, which differentiates the backward once more.
    Being the highest order, nothing differentiates this body in turn; the
    adjoint traversal runs as one operator so that a tracer records an atomic
    node rather than inlining the traversal into the graph.
    """
    h_u0, h_alpha, h_w0, h_w1, h_gw = grads
    if all(g is None for g in grads):
        return (None,) * 15
    (
        grad_out,
        x_local,
        z_all,
        u_final,
        alpha,
        w0t_all,
        w1t_all,
        gw_all,
        gwt_all,
        u0,
        grad_z_upstream,
        grad_u_upstream,
    ) = ctx.saved_tensors
    (
        grad_grad_out,
        grad_z_out,
        grad_u_final,
        grad_alpha_in,
        grad_w0t_out,
        grad_w1t_out,
        grad_gw_out,
        grad_u0_in,
        grad_gz_up,
        grad_gu_up,
    ) = _mixing_stack_train_bwd2_op(
        h_u0,
        h_alpha,
        h_w0,
        h_w1,
        h_gw,
        grad_out,
        x_local,
        z_all,
        u_final,
        alpha,
        w0t_all,
        w1t_all,
        gw_all,
        gwt_all,
        u0,
        grad_z_upstream,
        grad_u_upstream,
        int(ctx.lmax),
        int(ctx.focus_dim),
        bool(ctx.apply_alpha),
    )
    # inputs: grad_out, x_local, z_all, u_final, alpha, w0t_all, w1t_all,
    # gw_all, gwt_all, u0, grad_z_upstream, grad_u_upstream, lmax, focus_dim,
    # apply_alpha. The transposed gate projection is a pure layout copy of
    # ``gw_all``, so its gradient is folded into the untransposed channel.
    return (
        grad_grad_out,
        None,
        grad_z_out,
        grad_u_final,
        grad_alpha_in if bool(ctx.apply_alpha) else None,
        grad_w0t_out,
        grad_w1t_out,
        grad_gw_out,
        None,
        grad_u0_in,
        grad_gz_up if grad_z_upstream is not None else None,
        grad_gu_up if grad_u_upstream is not None else None,
        None,
        None,
        None,
    )


_mixing_stack_train_bwd_op.register_autograd(
    _mixing_stack_train_bwd_backward,
    setup_context=_mixing_stack_train_bwd_setup_context,
)


def _mixing_stack_setup_context(ctx, inputs, output):
    u0, alpha, w0_all, w1_all, gw_all, lmax, focus_dim, apply_alpha = inputs
    x_local, z_all, u_final = output
    ctx.save_for_backward(u0, alpha, x_local, z_all, u_final, w0_all, w1_all, gw_all)
    # The pre-activation and final-activation outputs usually have no
    # consumer; their cotangents must stay ``None`` rather than materialize
    # as zero surfaces the traversal would then add for nothing.
    ctx.set_materialize_grads(False)
    ctx.lmax = lmax
    ctx.focus_dim = focus_dim
    ctx.apply_alpha = apply_alpha


def _mixing_stack_backward(ctx, grad_out, grad_z, grad_u):
    u0, alpha, x_local, z_all, u_final, w0_all, w1_all, gw_all = ctx.saved_tensors
    # The second differentiation re-enters this backward through the saved
    # pre-activation and final-activation outputs alone; the result surface
    # has no cotangent on that path, and the traversal is linear in it.
    grad_out = (
        grad_out.contiguous() if grad_out is not None else torch.zeros_like(x_local)
    )
    # Training is distinguished by the parameters asking for gradients, with
    # two fallbacks: gradients arriving on the pre-activation or the
    # final-activation output, and the ambient grad mode of an eager
    # ``create_graph`` backward. A tracer compiles the backward with grad
    # disabled and reports its needs through ``needs_input_grad`` instead.
    wants_weights = any(ctx.needs_input_grad[2:5])
    if (
        wants_weights
        or grad_z is not None
        or grad_u is not None
        or torch.is_grad_enabled()
    ):
        # A force loss differentiates this backward again; the training
        # operator carries the hand-derived second order of the whole
        # traversal, so one fused operator serves both differentiations.
        grad_u0, grad_alpha, grad_w0, grad_w1, grad_gw = _mixing_stack_train_bwd_op(
            grad_out,
            x_local,
            z_all,
            u_final,
            alpha,
            w0_all.transpose(2, 3).contiguous(),
            w1_all.transpose(2, 3).contiguous(),
            gw_all,
            gw_all.transpose(2, 3).contiguous(),
            u0,
            grad_z,
            grad_u,
            ctx.lmax,
            ctx.focus_dim,
            ctx.apply_alpha,
        )
        return (
            grad_u0,
            grad_alpha if ctx.apply_alpha else None,
            grad_w0 if wants_weights else None,
            grad_w1 if wants_weights else None,
            grad_gw if wants_weights else None,
            None,
            None,
            None,
        )
    grad_u0, grad_alpha = _mixing_stack_bwd_op(
        grad_out,
        x_local,
        z_all,
        u_final,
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


_mixing_stack_op.register_autograd(
    _mixing_stack_backward, setup_context=_mixing_stack_setup_context
)
_mixing_stack_op.register_autocast("cuda", torch.bfloat16)
