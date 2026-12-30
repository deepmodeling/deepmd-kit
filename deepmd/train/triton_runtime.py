# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device tables shared by multi-tensor training kernels."""

from __future__ import (
    annotations,
)

import torch


def _has_triton() -> bool:
    # The autotuner resolves its driver when kernels are declared.
    try:
        import triton
    except ImportError:
        return False
    if torch.version.cuda is None or not torch.cuda.is_available():
        return False
    try:
        return triton.runtime.driver.active.get_current_target().backend == "cuda"
    except RuntimeError:
        return False


TRITON_AVAILABLE = _has_triton()


def dense_cuda(tensor: torch.Tensor, device: torch.device) -> bool:
    """Check that a typed pointer describes every logical element in order."""
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.device == device
        and tensor.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and tensor.is_contiguous()
        and not tensor.is_neg()
    )


def device_table(values: list[int], device: torch.device) -> torch.Tensor:
    """Transfer addresses or offsets without synchronizing the calling stream."""
    return torch.tensor(values, dtype=torch.int64, device="cpu", pin_memory=True).to(
        device, non_blocking=True
    )


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    TRITON_DTYPES = {
        torch.float32: tl.float32,
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
    }

    @triton.jit
    def lerp(x: tl.tensor, y: tl.tensor, weight: tl.constexpr) -> tl.tensor:
        # The subtraction uses the nearer endpoint, as in ATen's lerp.
        w = tl.full(x.shape, weight, tl.float32)
        if weight < 0.5:
            return tl.fma(y - x, w, x)
        return tl.fma(y - x, w - 1.0, y)

    @triton.jit
    def tile_owner(
        table: tl.tensor, block: tl.tensor, size: tl.tensor, stride: tl.constexpr
    ) -> tl.tensor:
        lo = 0
        hi = size
        while hi - lo > 1:
            mid = (lo + hi) // 2
            right = block >= tl.load(table + mid * stride + stride - 1)
            lo = tl.where(right, mid, lo)
            hi = tl.where(right, hi, mid)
        return table + lo * stride
