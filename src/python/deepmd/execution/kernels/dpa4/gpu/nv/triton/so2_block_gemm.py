# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
"""Block-diagonal SO(2) contractions with strided operands.

Each launch multiplies one diagonal block of the activation (F, E, K) and
the weights (F, K, N). Output tiles of width 64 must lie inside one block.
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

from . import (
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
def block_diag_gemm_reference(
    x_flat: Tensor, weight: Tensor, slices: list[tuple[int, int, int, int]]
) -> Tensor:
    """Eager ground truth: per-block ``bmm`` on the strided operands + concat.

    Parameters
    ----------
    x_flat : Tensor
        Activation with shape ``(F, E, K)``.
    weight : Tensor
        Block-diagonal weight presented as ``(F, K, N)`` (a strided view).
    slices : list of (int, int, int, int)
        The ``(in0, in1, out0, out1)`` diagonal blocks in m-major order.

    Returns
    -------
    Tensor
        Output with shape ``(F, E, N)``.
    """
    blocks = [
        torch.bmm(x_flat[:, :, in0:in1], weight[:, in0:in1, out0:out1])
        for in0, in1, out0, out1 in slices
    ]
    return torch.cat(blocks, dim=-1)


def _block_diag_gemm_bwd_reference(
    grad_out: Tensor, weight: Tensor, slices: list[tuple[int, int, int, int]]
) -> Tensor:
    """Eager backward: ``grad_x = grad_out @ W^T`` per diagonal block.

    This operator handles the activation gradient. The parent backward
    contracts the weight gradient separately when requested.

    Parameters
    ----------
    grad_out : Tensor
        Upstream gradient with shape ``(F, E, N)``.
    weight : Tensor
        Block-diagonal weight presented as ``(F, K, N)`` (a strided view).
    slices : list of (int, int, int, int)
        The ``(in0, in1, out0, out1)`` diagonal blocks in m-major order.

    Returns
    -------
    Tensor
        Activation gradient with shape ``(F, E, K)``.
    """
    n_focus, n_edge = grad_out.shape[0], grad_out.shape[1]
    k_total = weight.shape[1]
    grad_x = grad_out.new_zeros(n_focus, n_edge, k_total)
    for in0, in1, out0, out1 in slices:
        grad_x[:, :, in0:in1] = torch.bmm(
            grad_out[:, :, out0:out1],
            weight[:, in0:in1, out0:out1].transpose(1, 2),
        )
    return grad_x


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
        """One diagonal block: ``C[:, :, n0:n0+NLEN] = X[:, :, k0:k0+KLEN] @ W``.

        The strided operands (``x``, the permuted ``weight``, and the whole
        output) are passed as full buffers with the block offsets ``k0 / n0``
        applied inside the kernel; this keeps every access on the parent buffers
        (no ``reinterpret_tensor`` slice, which Inductor would otherwise clone on
        the strided focus-major layout). ``N`` is tiled at ``BN`` (a divisor of
        ``NLEN``) so no column is padded; the ``KLEN`` contraction is statically
        unrolled and pipelined.
        """
        pid = tl.program_id(0)
        bid = tl.program_id(1).to(tl.int64)
        num_pid_n: tl.constexpr = NLEN // BN
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (n0 + pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK)

        a_ptrs = (
            a_ptr + bid * sab + (offs_m[:, None] * sae + (k0 + offs_k[None, :]) * sak)
        )
        w_ptrs = (
            w_ptr + bid * swb + ((k0 + offs_k[:, None]) * swk + offs_n[None, :] * swn)
        )

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        m_mask = offs_m[:, None] < n_edge
        for _ in range(0, KLEN, BK):
            a = tl.load(a_ptrs, mask=m_mask, other=0.0)
            w = tl.load(w_ptrs)
            acc = tl.dot(a, w, acc, input_precision="ieee")
            a_ptrs += BK * sak
            w_ptrs += BK * swk

        c_ptrs = c_ptr + bid * scb + (offs_m[:, None] * sce + offs_n[None, :] * scn)
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask)


def _launch_forward(
    x_flat: Tensor, weight: Tensor, slices: list[tuple[int, int, int, int]], n_out: int
) -> Tensor:
    n_focus, n_edge, _ = x_flat.shape
    out = torch.empty(
        (n_focus, n_edge, n_out), dtype=x_flat.dtype, device=x_flat.device
    )
    if has_no_edges(n_edge):
        return out
    m_tiles = triton.cdiv(n_edge, _BM)
    for in0, in1, out0, out1 in slices:
        klen, nlen = in1 - in0, out1 - out0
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
    return out


def _unflatten_slices(slices_flat: list[int]) -> list[tuple[int, int, int, int]]:
    """Rebuild ``(in0, in1, out0, out1)`` blocks from the flat ``list[int]``.

    ``triton_op`` schema inference accepts ``list[int]`` but not
    ``list[list[int]]``, so the block table is carried as groups of four.
    """
    return [
        (slices_flat[i], slices_flat[i + 1], slices_flat[i + 2], slices_flat[i + 3])
        for i in range(0, len(slices_flat), 4)
    ]


def _forward_impl(x_flat: Tensor, weight: Tensor, slices_flat: list[int]) -> Tensor:
    slices = _unflatten_slices(slices_flat)
    if not supports_tensor(x_flat):
        return block_diag_gemm_reference(x_flat, weight, slices)
    n_out = max(out1 for _, _, _, out1 in slices)
    return _launch_forward(x_flat, weight, slices, n_out)


def _backward_impl(grad_out: Tensor, weight: Tensor, slices_flat: list[int]) -> Tensor:
    slices = _unflatten_slices(slices_flat)
    return _block_diag_gemm_bwd_reference(grad_out, weight, slices)


# ======================================================================
# Functional triton_op + fake + autograd registration
# ======================================================================
_bd_gemm_op = torch.library.triton_op(
    "sezm_triton::so2_block_diag_gemm", mutates_args=()
)(_forward_impl)

_bd_gemm_bwd_op = torch.library.triton_op(
    "sezm_triton::so2_block_diag_gemm_bwd", mutates_args=()
)(_backward_impl)


@_bd_gemm_op.register_fake
def _(x_flat, weight, slices_flat):
    n_out = max(slices_flat[3::4])
    return x_flat.new_empty((x_flat.shape[0], x_flat.shape[1], n_out))


@_bd_gemm_bwd_op.register_fake
def _(grad_out, weight, slices_flat):
    k_total = max(slices_flat[1::4])
    return grad_out.new_empty((grad_out.shape[0], grad_out.shape[1], k_total))


def block_diag_weight_grad(
    x_flat: Tensor, grad_out: Tensor, slices_flat: list[int]
) -> Tensor:
    """Contract the activation against the output cotangent, block by block.

    The weight gradient of the block-diagonal GEMM is the outer product
    ``x^T g`` restricted to the diagonal blocks; the structural zeros off the
    blocks stay zero. Each block is a single cuBLAS ``bmm`` over the edge axis,
    which is the shape cuBLAS handles best (a tall-skinny reduction of ``E``
    rows), so no Triton kernel is warranted here.

    The blocks tile the input axis contiguously, so the assembled gradient is a
    concatenation of zero-padded row bands rather than an in-place scatter, which
    keeps the whole expression differentiable for the third-order path that the
    backward's own autograd formula relies on.

    Parameters
    ----------
    x_flat : Tensor
        Activation with shape ``(F, E, K)``.
    grad_out : Tensor
        Output cotangent with shape ``(F, E, N)``.
    slices_flat : list[int]
        Diagonal blocks as flattened ``(in0, in1, out0, out1)`` groups.

    Returns
    -------
    Tensor
        Weight gradient with shape ``(F, K, N)``.
    """
    slices = _unflatten_slices(slices_flat)
    n_out = max(out1 for _, _, _, out1 in slices)
    bands = []
    for in0, in1, out0, out1 in slices:
        block = torch.bmm(
            x_flat[:, :, in0:in1].transpose(1, 2), grad_out[:, :, out0:out1]
        )  # (F, in1 - in0, out1 - out0)
        bands.append(
            torch.cat(
                [
                    block.new_zeros(block.shape[0], block.shape[1], out0),
                    block,
                    block.new_zeros(block.shape[0], block.shape[1], n_out - out1),
                ],
                dim=2,
            )
        )
    return torch.cat(bands, dim=1)


def _bd_gemm_setup_context(ctx, inputs, output):
    x_flat, weight, slices_flat = inputs
    ctx.save_for_backward(x_flat, weight)
    ctx.slices_flat = slices_flat


def _bd_gemm_backward(ctx, grad_out):
    x_flat, weight = ctx.saved_tensors
    needs_x, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
    grad_x = _bd_gemm_bwd_op(grad_out, weight, ctx.slices_flat) if needs_x else None
    grad_weight = (
        block_diag_weight_grad(x_flat, grad_out, ctx.slices_flat)
        if needs_weight
        else None
    )
    # ``slices_flat`` is a static block table.
    return grad_x, grad_weight, None


def _bd_gemm_bwd_setup_context(ctx, inputs, output):
    grad_out, weight, slices_flat = inputs
    ctx.save_for_backward(grad_out, weight)
    ctx.slices_flat = slices_flat


def _bd_gemm_bwd_backward(ctx, grad_grad_x):
    """Second order of the GEMM, bilinear in ``(x_flat, weight)``.

    The activation-gradient operator computes
    ``B_x(g, W)``, so the second order carries a single incoming cotangent and
    the bilinear identity reduces to one forward and one weight contraction.
    """
    grad_out, weight = ctx.saved_tensors
    if grad_grad_x is None:
        return None, None, None
    grad_grad_out = _bd_gemm_op(grad_grad_x, weight, ctx.slices_flat)
    grad_weight = block_diag_weight_grad(grad_grad_x, grad_out, ctx.slices_flat)
    return grad_grad_out, grad_weight, None


_bd_gemm_op.register_autograd(_bd_gemm_backward, setup_context=_bd_gemm_setup_context)
_bd_gemm_bwd_op.register_autograd(
    _bd_gemm_bwd_backward, setup_context=_bd_gemm_bwd_setup_context
)

# Under AMP the activation arrives in bfloat16 while the weight is still a
# float32 parameter, a mix the kernel cannot consume. The autocast rule casts
# every floating-point input to the training dtype exactly as the built-in
# matmuls do, and because the cast is recorded by autograd the parameter still
# accumulates a float32 gradient. It is inert outside an autocast region, so the
# inference and float32 paths are unaffected.
_bd_gemm_op.register_autocast("cuda", torch.bfloat16)


# ======================================================================
# Public API
# ======================================================================
def slices_supported(
    slices: list[tuple[int, int, int, int]], block_n: int = _BN
) -> bool:
    """Check that each slice boundary is a multiple of block_n.

    The default matches the column tile width of this kernel.
    """
    return all(
        edge % block_n == 0
        for in0, in1, out0, out1 in slices
        for edge in (in0, in1, out0, out1)
    )


def block_diag_gemm(
    x_flat: Tensor,
    weight: Tensor,
    slices: list[tuple[int, int, int, int]],
) -> Tensor:
    """Apply the ``BN=64`` block-diagonal GEMM ``(F, E, K) -> (F, E, N)``.

    Computes the same result as :func:`block_diag_gemm_reference` while avoiding
    both the block concatenation and any contiguity copy of the strided weight:
    one Triton launch per diagonal block streams only that block's contraction
    range from the strided operands, with the output ``N`` axis tiled at 64.

    Parameters
    ----------
    x_flat : Tensor
        Activation with shape ``(F, E, K)``.
    weight : Tensor
        Block-diagonal weight presented as ``(F, K, N)`` (may be strided).
    slices : list of (int, int, int, int)
        The ``(in0, in1, out0, out1)`` diagonal blocks in m-major order.

    Returns
    -------
    Tensor
        Output with shape ``(F, E, N)``.
    """
    slices_flat = [int(v) for s in slices for v in s]
    return _bd_gemm_op(x_flat, weight, slices_flat)
