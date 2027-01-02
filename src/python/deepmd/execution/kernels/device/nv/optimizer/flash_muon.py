# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric BF16 matrix products for single-matrix Newton-Schulz iterations."""

import torch
import triton
import triton.language as tl


def _get_autotune_config() -> list[triton.Config]:
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": blk_m,
                "BLOCK_SIZE_K": blk_k,
                "GROUP_SIZE_M": 8,
            },
            num_stages=n_stages,
            num_warps=n_warps,
        )
        for blk_m in [32, 64, 128]
        for blk_k in [32, 64]
        for n_stages in [3, 4, 5]
        for n_warps in [4, 8]
    ]


@triton.autotune(configs=_get_autotune_config(), key=["M", "K"])
@triton.jit
def _mmt_kernel(
    x: tl.tensor,
    y: tl.tensor,
    M: tl.tensor,
    K: tl.tensor,
    stride_xm: tl.tensor,
    stride_xk: tl.tensor,
    stride_ym: tl.tensor,
    stride_yn: tl.tensor,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
) -> None:
    """Compute y = x @ x.T, exploiting symmetry (upper triangle only)."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    # Only the upper triangle participates in the matrix product.
    if pid_m > pid_n:
        return

    offs_xm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_xn = (pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = x + (offs_xm[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    b_ptrs = x + (offs_xn[:, None] * stride_xm + offs_k[None, :] * stride_xk)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_M), dtype=tl.float32)
    for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, tl.permute(b, (1, 0)), accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_xk
        b_ptrs += BLOCK_SIZE_K * stride_xk

    c = accumulator.to(x.dtype.element_ty)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    c_ptrs = y + stride_ym * offs_cm[:, None] + stride_yn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, c, mask=c_mask)

    # Each off-diagonal tile also owns its lower-triangular transpose.
    if pid_m < pid_n:
        ct_ptrs = y + stride_ym * offs_cn[:, None] + stride_yn * offs_cm[None, :]
        ct_mask = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
        tl.store(ct_ptrs, tl.permute(c, (1, 0)), mask=ct_mask)


def _matmul_transpose_assign(d_in: torch.Tensor, d_out: torch.Tensor) -> None:
    """Compute d_out = d_in @ d_in.T using symmetric Triton tiles."""
    d_in = d_in.contiguous()
    M, K = d_in.shape
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(M, META["BLOCK_SIZE_M"]),
    )
    with torch.cuda.device(d_in.device):
        _mmt_kernel[grid](
            d_in,
            d_out,
            M,
            K,
            d_in.stride(0),
            d_in.stride(1),
            d_out.stride(0),
            d_out.stride(1),
        )


def flash_iteration(
    X: torch.Tensor,
    buf1: torch.Tensor,
    buf2: torch.Tensor,
    schedule: tuple[tuple[float, float, float], ...],
) -> torch.Tensor:
    """Apply symmetric products to one normalized wide matrix."""
    for a, b, c in schedule:
        _matmul_transpose_assign(X, buf1)
        _matmul_transpose_assign(buf1, buf2)
        X = a * X + (b * buf1 + c * buf2) @ X
    return X
