# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
"""Block-diagonal SO(2) contractions with strided operands.

Each launch multiplies one diagonal block of the activation (F, E, K) and
one weight block (F, K, N). Output tiles of width 64 must lie inside one block.
Float32 dot products use IEEE precision.

The backward pass computes gradients for the operands that require them.
The activation-gradient operator returns only grad_x and has its own
second-order rule. It uses batched matrix products so a compiled force
graph can share views of the output cotangent across blocks.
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

from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
    has_no_edges,
    supports_tensor,
)

__all__ = [
    "block_diag_gemm",
    "block_diag_gemm_reference",
    "slices_supported",
]


_BM = 128
_BN = 64
_BK = 32
_NUM_WARPS = 8
_NUM_STAGES = 3


# ======================================================================
# Eager reference / fallback implementation
# ======================================================================
def block_diag_gemm_reference(x_flat: Tensor, weights: list[Tensor]) -> Tensor:
    """Contract each input band against the weight of its absolute order."""
    inputs = x_flat.split([w.shape[1] for w in weights], dim=2)
    return torch.cat(
        [torch.bmm(x, w) for x, w in zip(inputs, weights, strict=True)], dim=2
    )


# ======================================================================
# Triton kernels (one launch per diagonal block; the block dims KLEN / NLEN are
# constexpr so the contraction loop is statically sized and fully pipelined)
# ======================================================================
if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _block_gemm_fwd_kernel(
        a_ptr,
        w_ptr,
        c_ptr,
        n_edge,
        k0,
        n0,
        sab,
        sae,
        sak,
        swb,
        swk,
        swn,
        scb,
        sce,
        scn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        KLEN: tl.constexpr,
        NLEN: tl.constexpr,
    ):
        """Read one strided weight block and write its columns of the shared output."""
        pid = tl.program_id(0)
        bid = tl.program_id(1).to(tl.int64)
        num_pid_n: tl.constexpr = NLEN // BN
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK)

        a_ptrs = (
            a_ptr + bid * sab + (offs_m[:, None] * sae + (k0 + offs_k[None, :]) * sak)
        )
        w_ptrs = w_ptr + bid * swb + offs_k[:, None] * swk + offs_n[None, :] * swn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        m_mask = offs_m[:, None] < n_edge
        for _ in range(0, KLEN, BK):
            a = tl.load(a_ptrs, mask=m_mask, other=0.0)
            w = tl.load(w_ptrs)
            acc = tl.dot(a, w, acc, input_precision="ieee")
            a_ptrs += BK * sak
            w_ptrs += BK * swk

        c_ptrs = (
            c_ptr + bid * scb + (offs_m[:, None] * sce + (n0 + offs_n[None, :]) * scn)
        )
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask)


def _forward_impl(x_flat: Tensor, weights: list[Tensor]) -> Tensor:
    if not supports_tensor(x_flat) or not all(
        w.device == x_flat.device
        and w.dtype is x_flat.dtype
        and w.shape[1] > 0
        and w.shape[1] % _BK == 0
        and w.shape[2] > 0
        and w.shape[2] % _BN == 0
        for w in weights
    ):
        return block_diag_gemm_reference(x_flat, weights)
    n_out = sum(w.shape[2] for w in weights)
    n_focus, n_edge, _ = x_flat.shape
    out = torch.empty(
        (n_focus, n_edge, n_out), dtype=x_flat.dtype, device=x_flat.device
    )
    if has_no_edges(n_edge):
        return out
    m_tiles = triton.cdiv(n_edge, _BM)
    in0 = out0 = 0
    for weight in weights:
        klen, nlen = weight.shape[1:]
        wrap_triton(_block_gemm_fwd_kernel)[(m_tiles * (nlen // _BN), n_focus)](
            x_flat,
            weight,
            out,
            n_edge,
            in0,
            out0,
            x_flat.stride(0),
            x_flat.stride(1),
            x_flat.stride(2),
            weight.stride(0),
            weight.stride(1),
            weight.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BM=_BM,
            BN=_BN,
            BK=_BK,
            KLEN=klen,
            NLEN=nlen,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
        in0 += klen
        out0 += nlen
    return out


def _backward_impl(grad_out: Tensor, weights: list[Tensor]) -> Tensor:
    """The diagonal blocks cover the entire input axis without overlap."""
    grad_x = grad_out.new_empty(*grad_out.shape[:2], sum(w.shape[1] for w in weights))
    in0 = out0 = 0
    for weight in weights:
        in1, out1 = in0 + weight.shape[1], out0 + weight.shape[2]
        grad_x[:, :, in0:in1] = torch.bmm(grad_out[:, :, out0:out1], weight.mT)
        in0, out0 = in1, out1
    return grad_x


_bd_gemm_op = torch.library.triton_op(
    "sezm_triton::so2_block_diag_gemm", mutates_args=()
)(_forward_impl)

_bd_gemm_bwd_op = torch.library.triton_op(
    "sezm_triton::so2_block_diag_gemm_bwd", mutates_args=()
)(_backward_impl)


@_bd_gemm_op.register_fake
def _(x_flat, weights):
    return x_flat.new_empty(*x_flat.shape[:2], sum(w.shape[2] for w in weights))


@_bd_gemm_bwd_op.register_fake
def _(grad_out, weights):
    return grad_out.new_empty(*grad_out.shape[:2], sum(w.shape[1] for w in weights))


def _weight_grads(
    x: Tensor, grad_out: Tensor, weights: list[Tensor], needs: list[bool]
) -> list[Tensor | None]:
    """Reduce each order over edges without materializing off-diagonal entries."""
    if not any(needs):
        return [None] * len(weights)
    inputs = x.split([w.shape[1] for w in weights], dim=2)
    outputs = grad_out.split([w.shape[2] for w in weights], dim=2)
    return [
        torch.bmm(a.mT, g) if trainable else None
        for a, g, trainable in zip(inputs, outputs, needs, strict=True)
    ]


def _setup_context(ctx, inputs, output):
    activation, weights = inputs
    ctx.save_for_backward(activation, *weights)


def _bd_gemm_backward(ctx, grad_out):
    x_flat, *weights = ctx.saved_tensors
    needs_x, needs_weights = ctx.needs_input_grad
    grad_x = _bd_gemm_bwd_op(grad_out, weights) if needs_x else None
    return grad_x, _weight_grads(x_flat, grad_out, weights, needs_weights)


def _bd_gemm_bwd_backward(ctx, grad_grad_x):
    """The adjoint of the activation gradient applies the original block map."""
    grad_out, *weights = ctx.saved_tensors
    needs_grad_out, needs_weights = ctx.needs_input_grad
    grad_grad_out = _bd_gemm_op(grad_grad_x, weights) if needs_grad_out else None
    return grad_grad_out, _weight_grads(grad_grad_x, grad_out, weights, needs_weights)


_bd_gemm_op.register_autograd(_bd_gemm_backward, setup_context=_setup_context)
_bd_gemm_bwd_op.register_autograd(_bd_gemm_bwd_backward, setup_context=_setup_context)

# Under CUDA bfloat16 autocast, cast every floating-point input to bfloat16
# so the kernel does not mix bfloat16 activations with float32 weights. CUDA
# float16 autocast is gated out by callers because register_autocast pins
# bfloat16 regardless of the active autocast dtype.
_bd_gemm_op.register_autocast("cuda", torch.bfloat16)


# ======================================================================
# Public API
# ======================================================================
def slices_supported(slices: list[tuple[int, int, int, int]]) -> bool:
    """The reduction and output axes require complete K and N tiles."""
    return all(
        in1 > in0
        and (in1 - in0) % _BK == 0
        and out1 > out0
        and (out1 - out0) % _BN == 0
        for in0, in1, out0, out1 in slices
    )


def block_diag_gemm(x_flat: Tensor, weights: list[Tensor]) -> Tensor:
    """Contract independent SO(2) orders into one focus-major activation.

    Parameters
    ----------
    x_flat : Tensor
        Activation with shape (F, E, sum(K)).
    weights : list[Tensor]
        Strided blocks in increasing absolute order, each with shape (F, K, N).
        Block sizes must satisfy :func:`slices_supported`.

    Returns
    -------
    Tensor
        Output with shape (F, E, sum(N)).
    """
    return _bd_gemm_op(x_flat, weights)
