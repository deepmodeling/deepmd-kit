# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic FP64 reduction over disjoint CUDA gradient tiles."""

import torch

from .triton_runtime import (
    TRITON_AVAILABLE,
    device_table,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from .triton_runtime import (
        TRITON_DTYPES,
        tile_owner,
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
