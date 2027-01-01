# SPDX-License-Identifier: LGPL-3.0-or-later
"""Triton address tables, gradient reduction and conditional model averaging."""

from __future__ import (
    annotations,
)

import torch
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


def device_table(values: list[int], device: torch.device) -> torch.Tensor:
    """Transfer addresses or offsets without synchronizing the calling stream."""
    return torch.tensor(values, dtype=torch.int64, device="cpu", pin_memory=True).to(
        device, non_blocking=True
    )


@triton.jit
def _squared_norm(
    table: tl.tensor,
    partial: tl.tensor,
    size: tl.tensor,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # Each row stores the gradient address, length and first block.
    block = tl.program_id(0)
    row = tile_owner(table, block, size, 3)
    grad = tl.load(row).to(tl.pointer_type(DTYPE))
    count = tl.load(row + 1)
    start = (block - tl.load(row + 2)) * BLOCK
    i = start + tl.arange(0, BLOCK)
    x = tl.load(grad + i, i < count, 0.0).to(tl.float32).to(tl.float64)
    tl.store(partial + block, tl.sum(x * x, 0))


def cuda_norm(grads: list[torch.Tensor]) -> torch.Tensor:
    """Read each element once and reduce disjoint FP64 partials in fixed order."""
    device = grads[0].device
    block = 4096
    layouts: dict[torch.dtype, list[int]] = {}
    counts: dict[torch.dtype, int] = {}
    for grad in grads:
        dtype = grad.dtype
        first = counts.get(dtype, 0)
        layouts.setdefault(dtype, []).extend((grad.data_ptr(), grad.numel(), first))
        counts[dtype] = first + (grad.numel() + block - 1) // block
    partial = torch.empty(sum(counts.values()), dtype=torch.float64, device=device)
    offset = 0
    with torch.cuda.device(device):
        for dtype, layout in layouts.items():
            _squared_norm[(counts[dtype],)](
                device_table(layout, device),
                partial[offset:],
                len(layout) // 3,
                TRITON_DTYPES[dtype],
                block,
            )
            offset += counts[dtype]
    return partial.sum().sqrt()


@triton.jit
def _conditional_average(
    table: tl.tensor,
    count: tl.tensor,
    skip: tl.tensor,
    weight: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    if tl.load(skip):
        return
    tile = tl.program_id(0)
    row = tile_owner(table, tile, count, 4)
    shadow = tl.load(row).to(tl.pointer_type(tl.float32))
    param = tl.load(row + 1).to(tl.pointer_type(tl.float32))
    i = (tile - tl.load(row + 3)) * BLOCK + tl.arange(0, BLOCK)
    valid = i < tl.load(row + 2)
    value = lerp(
        tl.load(shadow + i, valid, 0.0), tl.load(param + i, valid, 0.0), weight
    )
    tl.store(shadow + i, value, valid)


class ConditionalAverage:
    """Reuse the address table of one FP32 group while its parameters stay bound."""

    def __init__(self) -> None:
        self._pointers: list[int] = []
        self._table: torch.Tensor
        self._tiles = 0

    def update(
        self,
        shadows: list[torch.Tensor],
        params: list[torch.Tensor],
        skip: torch.Tensor,
        weight: float,
    ) -> None:
        block = 4096
        device = skip.device
        # ZeRO can change parameter backing storage on a bucket rebuild.
        pointers = [p.data_ptr() for p in params]
        if pointers != self._pointers:
            rows = []
            tiles = 0
            for shadow, ptr in zip(shadows, pointers, strict=True):
                rows.extend((shadow.data_ptr(), ptr, shadow.numel(), tiles))
                tiles += triton.cdiv(shadow.numel(), block)
            self._table = device_table(rows, device)
            self._pointers = pointers
            self._tiles = tiles
        if self._tiles:
            with torch.cuda.device(device):
                _conditional_average[(self._tiles,)](
                    self._table,
                    len(params),
                    skip,
                    weight,
                    block,
                    enable_fp_fusion=False,
                )
            torch.autograd.graph.increment_version(shadows)
