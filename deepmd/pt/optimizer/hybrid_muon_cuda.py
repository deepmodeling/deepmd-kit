# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-tensor HybridMuon updates with a fixed Newton-Schulz workspace."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import triton
import triton.language as tl

from .utils.magma import (
    MAGMA_EMA_DECAY,
    MAGMA_EPS,
    MAGMA_MIN_SCALE,
    MAGMA_SIGMOID_MAX,
    MAGMA_SIGMOID_MIN,
    MAGMA_TAU,
)
from .utils.newton_schulz import (
    NS_EPS,
)
from .utils.triton_runtime import (
    TRITON_DTYPES,
    device_table,
    lerp,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from .utils.newton_schulz import (
        _GramNewtonSchulzOrthogonalizer,
    )


@triton.jit
def _load_pointer(table: tl.tensor, dtype: tl.constexpr) -> tl.tensor:
    return tl.load(table).to(tl.pointer_type(dtype))


@triton.jit
def _gradient(
    ptr: tl.tensor, index: tl.tensor, valid: tl.tensor, scale: tl.tensor
) -> tl.tensor:
    g = tl.load(ptr + index, valid, 0.0)
    if scale is not None:
        g = (g.to(tl.float32) * tl.load(scale).to(g.dtype).to(tl.float32)).to(g.dtype)
    return g.to(tl.float32)


@triton.jit
def _adam_step(
    rows: tl.tensor,
    skip: tl.tensor,
    owners: tl.tensor,
    grads: tl.tensor,
    clip: tl.tensor,
    lr: tl.tensor,
    beta1_pow: tl.tensor,
    beta2_pow: tl.tensor,
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    factor: tl.constexpr,
    decay: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    if skip is not None:
        if tl.load(skip):
            return
    tile = tl.program_id(0)
    row = rows + 9 * tl.load(owners + tile)
    p = _load_pointer(row, dtype)
    g = _load_pointer(grads + tl.load(row + 1), dtype)
    m = _load_pointer(row + 2, tl.float32)
    v = _load_pointer(row + 3, tl.float32)
    i = (tile - tl.load(row + 4)) * BLOCK + tl.arange(0, BLOCK)
    valid = i < tl.load(row + 5)
    rate = tl.load(lr) * factor
    if beta1_pow is None:
        c1 = tl.load(_load_pointer(row + 6, tl.float32))
        c2 = tl.load(_load_pointer(row + 7, tl.float32))
    else:
        c1 = 1.0 - tl.load(beta1_pow)
        c2 = 1.0 - tl.load(beta2_pow)
    grad = _gradient(g, i, valid, clip)
    first = lerp(tl.load(m + i, valid, 0.0), grad, 1.0 - beta1)
    second = lerp(tl.load(v + i, valid, 0.0), grad * grad, 1.0 - beta2)
    tl.store(m + i, first, valid)
    tl.store(v + i, second, valid)
    value = tl.load(p + i, valid, 0.0).to(tl.float32)
    if decay > 0.0:
        value = (
            (value * (1.0 - rate * decay * tl.load(row + 8).to(tl.float32)))
            .to(dtype)
            .to(tl.float32)
        )
    denom = tl.sqrt_rn(tl.div_rn(second, c2)) + eps
    delta = tl.div_rn(first, denom) * tl.div_rn(rate, c1)
    tl.store(p + i, value - delta.to(dtype).to(tl.float32), valid)


@triton.jit
def _matrix_tile(row: tl.tensor, tile: tl.tensor, TILE: tl.constexpr) -> tuple:
    # The parameter layout is contiguous. The iteration layout always has m <= n.
    nr = tl.load(row + 4)
    nc = tl.load(row + 5)
    local = tile - tl.load(row + 6)
    width = tl.cdiv(nc, TILE)
    i = local // width * TILE + tl.arange(0, TILE)
    j = local % width * TILE + tl.arange(0, TILE)
    index = i[:, None] * nc + j[None, :]
    valid = (i[:, None] < nr) & (j[None, :] < nc)
    return index, valid, nr, nc, i, j


@triton.jit
def _muon_prepare(
    rows: tl.tensor,
    skip: tl.tensor,
    owners: tl.tensor,
    grads: tl.tensor,
    clip: tl.tensor,
    updates: tl.tensor,
    partial: tl.tensor,
    momentum: tl.constexpr,
    gram: tl.constexpr,
    magma: tl.constexpr,
    dtype: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    row = rows + 10 * tl.load(owners + tile)
    grad = _load_pointer(grads + tl.load(row), dtype)
    buf = _load_pointer(row + 1, dtype)
    index, valid, nr, nc, i, j = _matrix_tile(row, tile, TILE)
    g = _gradient(grad + tl.load(row + 3), index, valid, clip)
    m = lerp(tl.load(buf + index, valid, 0.0).to(tl.float32), g, 1.0 - momentum)
    m = m.to(dtype).to(tl.float32)
    if skip is not None:
        enabled = ~tl.load(skip)
        m = tl.where(enabled, m, 0.0)
        g = tl.where(enabled, g, 0.0)
    tl.store(buf + index, m, valid if skip is None else valid & enabled)
    u = lerp(g, m, momentum).to(dtype).to(tl.float32)
    if not gram:
        u = u.to(tl.bfloat16).to(tl.float32)
    out = updates + tl.load(row + 8)
    if nr > nc:
        wide = j[:, None] * nr + i[None, :]
        tl.store(out + wide, tl.trans(u), tl.trans(valid))
    else:
        tl.store(out + index, u, valid)
    # One disjoint set of partials per tile keeps the reduction deterministic.
    stride = tl.num_programs(0)
    tl.store(partial + tile, tl.sum(u * u))
    if magma:
        tl.store(partial + stride + tile, tl.sum(g * g))
        tl.store(partial + 2 * stride + tile, tl.sum(m * m))
        tl.store(partial + 3 * stride + tile, tl.sum(g * m))


@triton.jit
def _segment_sum(
    values: tl.tensor, first: tl.tensor, end: tl.tensor, BLOCK: tl.constexpr
) -> tl.tensor:
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for start in range(first, end, BLOCK):
        k = start + tl.arange(0, BLOCK)
        acc += tl.load(values + k, k < end, 0.0)
    return tl.sum(acc, 0)


@triton.jit
def _muon_scales(
    rows: tl.tensor,
    skip: tl.tensor,
    partial: tl.tensor,
    base: tl.tensor,
    factors: tl.tensor,
    stride: tl.tensor,
    gram: tl.constexpr,
    magma: tl.constexpr,
    dtype: tl.constexpr,
    eps: tl.constexpr,
    tau: tl.constexpr,
    mag_eps: tl.constexpr,
    ema: tl.constexpr,
    minimum: tl.constexpr,
    low: tl.constexpr,
    high: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    mat = tl.program_id(0)
    row = rows + 10 * mat
    first, end = tl.load(row + 6), tl.load(row + 7)
    norm = tl.sqrt_rn(_segment_sum(partial, first, end, BLOCK))
    if gram:
        norm += eps
    else:
        norm = tl.maximum(norm, eps).to(tl.bfloat16).to(tl.float32)
    scale = tl.load(base + mat)
    if magma:
        gg = _segment_sum(partial + stride, first, end, BLOCK)
        mm = _segment_sum(partial + 2 * stride, first, end, BLOCK)
        gm = _segment_sum(partial + 3 * stride, first, end, BLOCK)
        cosine = tl.div_rn(gm, tl.maximum(tl.sqrt_rn(gg) * tl.sqrt_rn(mm), mag_eps))
        raw = (tl.sigmoid(tl.clamp(cosine, -1.0, 1.0) / tau) - low) / (high - low)
        score = _load_pointer(row + 9, tl.float32)
        value = tl.load(score) * ema + tl.clamp(raw, 0.0, 1.0) * (1.0 - ema)
        tl.store(score, value, None if skip is None else ~tl.load(skip))
        damping = minimum + (1.0 - minimum) * value
        if gram and dtype == tl.float32:
            scale *= damping
        else:
            # Half-precision outputs round both scale operations in the iteration dtype.
            tl.store(factors + mat * 3 + 2, damping)
    tl.store(factors + mat * 3, norm)
    tl.store(factors + mat * 3 + 1, scale)


@triton.jit
def _normalize(
    rows: tl.tensor,
    owners: tl.tensor,
    updates: tl.tensor,
    factors: tl.tensor,
    normalized: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    mat = tl.load(owners + tile)
    row = rows + 10 * mat
    local = tile - tl.load(row + 6)
    index = local * BLOCK + tl.arange(0, BLOCK)
    valid = index < tl.load(row + 4) * tl.load(row + 5)
    pos = index + tl.load(row + 8)
    x = tl.load(updates + pos, valid, 0.0)
    tl.store(normalized + pos, tl.div_rn(x, tl.load(factors + mat * 3)), valid)


@triton.jit
def _muon_apply(
    rows: tl.tensor,
    skip: tl.tensor,
    owners: tl.tensor,
    output: tl.tensor,
    factors: tl.tensor,
    lr: tl.tensor,
    decay: tl.constexpr,
    gram: tl.constexpr,
    magma: tl.constexpr,
    dtype: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    if skip is not None:
        if tl.load(skip):
            return
    tile = tl.program_id(0)
    mat = tl.load(owners + tile)
    row = rows + 10 * mat
    p = _load_pointer(row + 2, dtype)
    index, valid, nr, nc, i, j = _matrix_tile(row, tile, TILE)
    out = output + tl.load(row + 8)
    if nr > nc:
        wide = j[:, None] * nr + i[None, :]
        u = tl.trans(tl.load(out + wide, tl.trans(valid), 0.0))
    else:
        u = tl.load(out + index, valid, 0.0)
    scale = tl.load(factors + mat * 3 + 1)
    # The Gram projection returns to the parameter dtype before scaling.
    # The standard iteration retains BF16 through the two scaling operations.
    update_dtype: tl.constexpr = dtype if gram else tl.bfloat16
    delta = (u.to(update_dtype).to(tl.float32) * scale).to(update_dtype)
    if magma and update_dtype != tl.float32:
        damping = tl.load(factors + mat * 3 + 2).to(update_dtype)
        delta = (delta.to(tl.float32) * damping.to(tl.float32)).to(update_dtype)
    rate = tl.load(lr)
    step = (rate.to(update_dtype).to(tl.float32) * delta.to(tl.float32)).to(
        update_dtype
    )
    value = tl.load(p + index, valid, 0.0).to(tl.float32)
    if decay > 0:
        value = (value * (1.0 - rate * decay)).to(dtype).to(tl.float32)
    tl.store(p + index, value - step.to(dtype).to(tl.float32), valid)


class AdamBatch:
    """Static address and tile tables for the active Adam and AdamW parameters.

    Each row holds the parameter address, gradient index, two moment addresses,
    tile start, element count, optional clock addresses and decay membership.
    """

    BLOCK = 1024

    def __init__(
        self,
        params: list[torch.Tensor],
        state: dict,
        indices: dict[int, int],
        decay: set[int],
    ) -> None:
        rows = []
        owners = []
        for index, p in enumerate(params):
            slot = state[p]
            clocks = [
                slot[k].data_ptr() if k in slot else 0
                for k in ("bias_correction1", "bias_correction2")
            ]
            rows.extend(
                (
                    p.data_ptr(),
                    indices[id(p)],
                    slot["exp_avg"].data_ptr(),
                    slot["exp_avg_sq"].data_ptr(),
                    len(owners),
                    p.numel(),
                    *clocks,
                    int(id(p) in decay),
                )
            )
            owners.extend([index] * triton.cdiv(p.numel(), self.BLOCK))
        self.rows = device_table(rows, params[0].device)
        self.owners = device_table(owners, params[0].device)
        self.dtype = TRITON_DTYPES[params[0].dtype]

    def apply(
        self,
        group: dict[str, Any],
        grads: torch.Tensor,
        clip: torch.Tensor | None,
        factor: float,
        eps: float,
        individual: bool,
        skip: torch.Tensor | None,
    ) -> None:
        _adam_step[(self.owners.numel(),)](
            self.rows,
            skip,
            self.owners,
            grads,
            clip,
            group["lr_device"],
            None if individual else group["beta1_pow_device"],
            None if individual else group["beta2_pow_device"],
            *group["adam_betas"],
            eps,
            factor,
            group["weight_decay"],
            self.dtype,
            self.BLOCK,
            enable_fp_fusion=False,
        )


class MuonBatch:
    """A packed wide layout shared by all matrices using one iteration dtype.

    Each slice records its gradient index, momentum and parameter addresses,
    gradient offset, physical shape, tile interval, wide offset and score address.
    Matrices are ordered by short axis and then by long axis,
    so all equal-shape products use ordinary strided batches.
    """

    TILE = 32

    def __init__(
        self,
        entries: list[dict[str, Any]],
        state: dict,
        indices: dict[int, int],
        workspace: torch.Tensor,
        gram: bool,
        magma: bool,
    ) -> None:
        self.gram = gram
        self.magma = magma
        self.dtype = TRITON_DTYPES[entries[0]["param"].dtype]
        self.groups: dict[int, dict[int, int]] = {}
        rows = []
        owners = []
        scales = []
        offset = 0
        for entry in sorted(entries, key=lambda x: sorted((x["rows"], x["cols"]))):
            p = entry["param"]
            slot = state[p]
            nr, nc = entry["rows"], entry["cols"]
            m, n = sorted((nr, nc))
            batch = entry["batch_size"]
            widths = self.groups.setdefault(m, {})
            widths[n] = widths.get(n, 0) + batch
            tiles = triton.cdiv(nr, self.TILE) * triton.cdiv(nc, self.TILE)
            for j in range(batch):
                start = j * nr * nc
                rows.extend(
                    (
                        indices[id(p)],
                        slot["momentum_buffer"].data_ptr() + start * p.element_size(),
                        p.data_ptr() + start * p.element_size(),
                        start,
                        nr,
                        nc,
                        len(owners),
                        len(owners) + tiles,
                        offset,
                        slot["magma_score"][j].data_ptr() if magma else 0,
                    )
                )
                owners.extend([len(scales)] * tiles)
                scales.append(entry["scale"])
                offset += nr * nc
        device = workspace.device
        self.rows = device_table(rows, device)
        self.owners = device_table(owners, device)
        self.base = torch.tensor(scales, dtype=torch.float32, device=device)
        self.updates = workspace[:offset]
        self.partial = torch.empty(
            (4 if magma else 1, len(owners)), device=device, dtype=torch.float32
        )

    def prepare(
        self,
        grads: torch.Tensor,
        clip: torch.Tensor | None,
        momentum: float,
        skip: torch.Tensor | None,
    ) -> None:
        _muon_prepare[(self.owners.numel(),)](
            self.rows,
            skip,
            self.owners,
            grads,
            clip,
            self.updates,
            self.partial,
            momentum,
            self.gram,
            self.magma,
            self.dtype,
            self.TILE,
            enable_fp_fusion=False,
        )

    def apply(
        self,
        lr: torch.Tensor,
        decay: float,
        orthogonalizer: _GramNewtonSchulzOrthogonalizer,
        standard: Callable[[torch.Tensor, torch.Tensor], None],
        skip: torch.Tensor | None,
    ) -> None:
        """Reduce slice statistics, orthogonalize and apply the wide updates."""
        factors = self.base.new_empty((self.base.numel(), 3))
        _muon_scales[(self.base.numel(),)](
            self.rows,
            skip,
            self.partial,
            self.base,
            factors,
            self.owners.numel(),
            self.gram,
            self.magma,
            self.dtype,
            NS_EPS,
            MAGMA_TAU,
            MAGMA_EPS,
            MAGMA_EMA_DECAY,
            MAGMA_MIN_SCALE,
            MAGMA_SIGMOID_MIN,
            MAGMA_SIGMOID_MAX,
            256,
        )
        inputs = torch.empty_like(
            self.updates, dtype=torch.float16 if self.gram else torch.bfloat16
        )
        _normalize[(self.owners.numel(),)](
            self.rows,
            self.owners,
            self.updates,
            factors,
            inputs,
            self.TILE**2,
        )
        outputs = torch.empty_like(inputs)
        pos = 0
        for m, widths in self.groups.items():
            blocks = []
            results = []
            for n, batch in widths.items():
                size = batch * m * n
                blocks.append(inputs[pos : pos + size].view(batch, m, n))
                results.append(outputs[pos : pos + size].view(batch, m, n))
                pos += size
            if self.gram:
                orthogonalizer.iterate(blocks, results)
            else:
                for x, y in zip(blocks, results, strict=True):
                    standard(x, y)
        _muon_apply[(self.owners.numel(),)](
            self.rows,
            skip,
            self.owners,
            outputs,
            factors,
            lr,
            decay,
            self.gram,
            self.magma,
            self.dtype,
            self.TILE,
            enable_fp_fusion=False,
        )
