# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-tensor HybridMuon updates with a fixed Newton-Schulz workspace."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)
from weakref import (
    WeakValueDictionary,
)

import torch
import triton
import triton.language as tl

from deepmd.execution.kernels.device.nv.optimizer.multi_tensor import (
    TRITON_DTYPES,
    device_table,
    lerp,
)
from deepmd.execution.kernels.optimizer.muon import (
    ADAM_EPS,
    MAGMA_EMA_DECAY,
    MAGMA_EPS,
    MAGMA_MIN_SCALE,
    MAGMA_SIGMOID_MAX,
    MAGMA_SIGMOID_MIN,
    MAGMA_TAU,
    NS_EPS,
    NS_SCALE,
)
from deepmd.execution.runtime.cache import (
    BoundedCache,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.execution.kernels.optimizer.muon import (
        GramNewtonSchulz,
        MuonGroup,
        MuonMatrix,
        StandardNewtonSchulz,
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
        g = (g.to(tl.float32) * tl.load(scale).to(tl.float32)).to(g.dtype)
    return g.to(tl.float32)


@triton.jit
def _adam_step(
    rows: tl.tensor,
    skip: tl.tensor,
    owners: tl.tensor,
    grads: tl.tensor,
    clip: tl.tensor,
    lr: tl.tensor,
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
    c1 = tl.load(_load_pointer(row + 6, tl.float32))
    c2 = tl.load(_load_pointer(row + 7, tl.float32))
    grad = _gradient(g, i, valid, clip)
    first = lerp(tl.load(m + i, valid, 0.0), grad, 1.0 - beta1)
    second = tl.load(v + i, valid, 0.0) * beta2 + (grad * (1.0 - beta2)) * grad
    tl.store(m + i, first, valid)
    tl.store(v + i, second, valid)
    value = tl.load(p + i, valid, 0.0).to(tl.float32)
    if decay > 0.0:
        value = (
            (value * (1.0 - rate * decay * tl.load(row + 8).to(tl.float32)))
            .to(dtype)
            .to(tl.float32)
        )
    denom = tl.div_rn(tl.sqrt_rn(second), tl.sqrt_rn(c2)) + eps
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
    transpose = nr > nc
    if transpose:
        wide = j[:, None] * nr + i[None, :]
        mask = tl.trans(valid)
    else:
        wide = index
        mask = valid
    return index, valid, wide, mask, transpose


@triton.jit
def _scaled_tile(x: tl.tensor) -> tuple:
    # A tile has 1024 elements. Powers of two keep its largest nonzero
    # magnitude between 2**-53 and 2**52, so its FP32 sum of squares
    # stays in range for all finite inputs, including subnormals.
    peak = tl.max(tl.abs(x))
    scale = tl.where(peak > 2.0**52, 2.0**-76, tl.where(peak < 2.0**-52, 2.0**96, 1.0))
    return x * scale, (1.0 / scale).to(tl.float64)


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
    ns_scale: tl.constexpr,
    gram: tl.constexpr,
    magma: tl.constexpr,
    dtype: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    row = rows + 10 * tl.load(owners + tile)
    grad = _load_pointer(grads + tl.load(row), dtype)
    buf = _load_pointer(row + 1, dtype)
    index, valid, wide, mask, transpose = _matrix_tile(row, tile, TILE)
    g = _gradient(grad + tl.load(row + 3), index, valid, clip)
    # Halving the endpoints keeps their difference finite even for
    # opposite gradients near the upper limit of FP32.
    previous = tl.load(buf + index, valid, 0.0).to(tl.float32)
    m = 2.0 * lerp(0.5 * previous, 0.5 * g, 1.0 - momentum)
    m = m.to(dtype).to(tl.float32)
    if skip is not None:
        enabled = ~tl.load(skip)
        m = tl.where(enabled, m, 0.0)
        g = tl.where(enabled, g, 0.0)
    tl.store(buf + index, m, valid if skip is None else valid & enabled)
    u = (2.0 * lerp(0.5 * g, 0.5 * m, momentum)).to(dtype).to(tl.float32) * ns_scale
    if not gram:
        u = u.to(tl.bfloat16).to(tl.float32)
    out = updates + tl.load(row + 8)
    if transpose:
        u_wide = tl.trans(u)
    else:
        u_wide = u
    tl.store(out + wide, u_wide, mask)
    # One disjoint set of partials per tile keeps the reduction deterministic.
    stride = tl.num_programs(0)
    u, su = _scaled_tile(u)
    tl.store(partial + tile, tl.sum(u * u) * su * su)
    if magma:
        g, sg = _scaled_tile(g)
        m, sm = _scaled_tile(m)
        tl.store(partial + stride + tile, tl.sum(g * g) * sg * sg)
        tl.store(partial + 2 * stride + tile, tl.sum(m * m) * sm * sm)
        tl.store(partial + 3 * stride + tile, tl.sum(g * m) * sg * sm)


@triton.jit
def _segment_sum(
    values: tl.tensor, first: tl.tensor, end: tl.tensor, BLOCK: tl.constexpr
) -> tl.tensor:
    acc = tl.full((BLOCK,), 0.0, tl.float64)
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
    norm = tl.sqrt(_segment_sum(partial, first, end, BLOCK)).to(tl.float32)
    if gram:
        norm += eps
    else:
        norm = tl.maximum(norm, eps).to(tl.bfloat16).to(tl.float32)
    scale = tl.load(base + mat)
    if magma:
        gg = _segment_sum(partial + stride, first, end, BLOCK)
        mm = _segment_sum(partial + 2 * stride, first, end, BLOCK)
        gm = _segment_sum(partial + 3 * stride, first, end, BLOCK)
        cosine = (gm / tl.maximum(tl.sqrt(gg) * tl.sqrt(mm), mag_eps)).to(tl.float32)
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
    index, valid, wide, mask, transpose = _matrix_tile(row, tile, TILE)
    out = output + tl.load(row + 8)
    u = tl.load(out + wide, mask, 0.0)
    if transpose:
        u = tl.trans(u)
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
    tile start, element count, clock addresses and decay membership.
    """

    BLOCK = 1024

    def __init__(
        self,
        active: MuonGroup,
        indices: dict[int, int],
    ) -> None:
        rows = []
        owners = []
        decay = {id(p) for p in active.decay}
        for index, p in enumerate(active.adam):
            clocks = [c[index].data_ptr() for c in active.corrections]
            rows.extend(
                (
                    p.data_ptr(),
                    indices[id(p)],
                    active.averages[index].data_ptr(),
                    active.squares[index].data_ptr(),
                    len(owners),
                    p.numel(),
                    *clocks,
                    int(id(p) in decay),
                )
            )
            owners.extend([index] * triton.cdiv(p.numel(), self.BLOCK))
        self.rows = device_table(rows, active.adam[0].device)
        self.owners = device_table(owners, active.adam[0].device)
        self.dtype = TRITON_DTYPES[active.adam[0].dtype]

    def apply(
        self,
        active: MuonGroup,
        grads: torch.Tensor,
        clip: torch.Tensor | None,
        skip: torch.Tensor | None,
    ) -> None:
        group = active.group
        _adam_step[(self.owners.numel(),)](
            self.rows,
            skip,
            self.owners,
            grads,
            clip,
            group["lr_device"],
            *group["adam_betas"],
            ADAM_EPS,
            active.adam_factor,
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
        entries: list[MuonMatrix],
        workspace: torch.Tensor,
    ) -> None:
        self.gram = entries[0].gram
        self.magma = entries[0].score is not None
        self.dtype = TRITON_DTYPES[entries[0].param.dtype]
        self.groups: dict[int, dict[int, int]] = {}
        self._slices: list[list[tuple[int, ...]]] = []
        owners = []
        scales = []
        offset = 0
        for entry in entries:
            nr, nc = entry.rows, entry.cols
            m, n = sorted((nr, nc))
            batch = entry.batch_size
            widths = self.groups.setdefault(m, {})
            widths[n] = widths.get(n, 0) + batch
            tiles = triton.cdiv(nr, self.TILE) * triton.cdiv(nc, self.TILE)
            slices = []
            for j in range(batch):
                slices.append(
                    (j * nr * nc, nr, nc, len(owners), len(owners) + tiles, offset)
                )
                owners.extend([len(scales)] * tiles)
                scales.append(entry.scale)
                offset += nr * nc
            self._slices.append(slices)
        device = workspace.device
        self._bound: torch.Tensor | None = None
        self.rows = torch.empty(len(scales) * 10, dtype=torch.int64, device=device)
        self.owners = device_table(owners, device)
        self.base = torch.tensor(scales, dtype=torch.float32, device=device)
        self.updates = workspace[:offset]
        self.partial = torch.empty(
            (4 if self.magma else 1, len(owners)), device=device, dtype=torch.float64
        )

    def addresses(
        self, entries: list[MuonMatrix], indices: dict[int, int]
    ) -> torch.Tensor:
        """Bind parameter-specific pointers to the fixed matrix layout."""
        rows = []
        for entry, slices in zip(entries, self._slices, strict=True):
            p = entry.param
            for j, meta in enumerate(slices):
                start = meta[0] * p.element_size()
                rows.extend(
                    (
                        indices[id(p)],
                        entry.momentum.data_ptr() + start,
                        p.data_ptr() + start,
                        *meta,
                        entry.score[j].data_ptr() if entry.score is not None else 0,
                    )
                )
        return torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True)

    def prepare(
        self,
        rows: torch.Tensor,
        grads: torch.Tensor,
        clip: torch.Tensor | None,
        momentum: float,
        skip: torch.Tensor | None,
    ) -> None:
        # Replay reads the same device table. Switch its contents on the
        # update stream only when a different set of owners uses the layout.
        if self._bound is not rows:
            self.rows.copy_(rows, non_blocking=True)
            self._bound = rows
        _muon_prepare[(self.owners.numel(),)](
            self.rows,
            skip,
            self.owners,
            grads,
            clip,
            self.updates,
            self.partial,
            momentum,
            NS_SCALE,
            self.gram,
            self.magma,
            self.dtype,
            self.TILE,
            enable_fp_fusion=False,
        )

    def apply(
        self,
        group: dict[str, Any],
        gram: GramNewtonSchulz,
        standard: StandardNewtonSchulz,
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
            NS_EPS * NS_SCALE,
            MAGMA_TAU,
            MAGMA_EPS,
            MAGMA_EMA_DECAY,
            MAGMA_MIN_SCALE,
            MAGMA_SIGMOID_MIN,
            MAGMA_SIGMOID_MAX,
            32,
            num_warps=1,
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
                gram.iterate(blocks, results)
            else:
                for x, y in zip(blocks, results, strict=True):
                    standard.iterate(x, allow_flash=not group["enable_gram"], out=y)
        _muon_apply[(self.owners.numel(),)](
            self.rows,
            skip,
            self.owners,
            outputs,
            factors,
            group["lr_device"],
            group["weight_decay"],
            self.gram,
            self.magma,
            self.dtype,
            self.TILE,
            enable_fp_fusion=False,
        )


@dataclass(slots=True, weakref_slot=True)
class _Iteration:
    """A fixed matrix layout shared by equivalent active parameter sets."""

    batches: list[tuple[dict[str, Any], MuonBatch]]
    warmups: int = 0
    graph: torch.cuda.CUDAGraph | None = None


@dataclass(slots=True)
class _UpdatePlan:
    """One set of gradient owners and their address tables."""

    parameters: list[torch.Tensor]
    adam: list[tuple[MuonGroup, AdamBatch]]
    matrices: _Iteration
    rows: list[torch.Tensor]


class CudaMuon:
    """Manage update tables and CUDA graphs for one optimizer binding.

    Parameter storage and captured options must stay fixed. Each step supplies
    a fresh gradient pointer table, and the scheduled rate lives in a device
    scalar shared by eager updates and replays.
    """

    _WARMUP_STEPS = 2

    def __init__(
        self,
        standard: StandardNewtonSchulz,
        gram: GramNewtonSchulz,
        use_cuda_graph: bool,
    ) -> None:
        self._standard = standard
        self._gram = gram
        self._use_cuda_graph = use_cuda_graph
        # Independent task sampling can produce a distinct active subset each
        # step. Only the derived tables and captures belong to this cache.
        self._plans: BoundedCache[tuple[int, ...], _UpdatePlan] = BoundedCache()
        # A layout survives while at least one resident plan uses it.
        self._layouts: WeakValueDictionary[tuple, _Iteration] = WeakValueDictionary()
        self._initialized: set[int] = set()
        self._workspaces: dict[int, torch.Tensor] = {}
        self._key: tuple[Any, ...] = ()
        self._graph_pool: Any | None = None
        self._capture_stream: torch.cuda.Stream | None = None

    def clear(self) -> None:
        """Release the captures and all buffers whose addresses they use."""
        self._plans.clear()
        self._layouts.clear()
        self._initialized.clear()
        self._workspaces.clear()
        self._standard.buffers.clear()
        self._graph_pool = None
        self._capture_stream = None

    def bind(
        self,
        parameters: tuple[torch.Tensor, ...],
        groups: list[dict[str, Any]],
        skip: torch.Tensor | None,
    ) -> None:
        """Invalidate stale plans before deciding whether a skip can stay on device."""
        # ZeRO may reassign parameter storage without changing the active set.
        key = (
            parameters[0].device,
            parameters[0].dtype,
            skip.data_ptr() if skip is not None else None,
            tuple(p.data_ptr() for p in parameters),
            tuple(
                (
                    group["weight_decay"],
                    group["lr_adjust"],
                    group["lr_adjust_coeff"],
                    group["enable_gram"],
                    group["magma_muon"],
                )
                for group in groups
            ),
        )
        if key != self._key:
            self.clear()
            self._key = key

    def ready(self, signature: tuple[int, ...], *, individual_clocks: bool) -> bool:
        """Whether a skipped update can leave all persistent state unchanged."""
        # With individual clocks, an unseen combination of initialized
        # owners only needs new address tables. Group clocks may have to split.
        if individual_clocks:
            return self._initialized.issuperset(signature)
        return signature in self._plans

    def _build_plan(
        self,
        parameters: list[torch.Tensor],
        groups: list[MuonGroup],
    ) -> _UpdatePlan:
        indices = {id(p): i for i, p in enumerate(parameters)}
        adam = [(group, AdamBatch(group, indices)) for group in groups if group.adam]
        batches = []
        for index, active in enumerate(groups):
            for gram in (True, False):
                entries = [e for e in active.muon if e.gram == gram]
                if entries:
                    entries.sort(key=lambda x: sorted((x.rows, x.cols)))
                    batches.append((index, entries))

        # A captured iteration uses the group's scalars and a stable table
        # of addresses. The owners may change when the layout is identical.
        layout = tuple(
            (i, tuple((e.batch_size, e.rows, e.cols) for e in entries))
            for i, entries in batches
        )
        iteration = self._layouts.get(layout)
        if iteration is None:
            iteration = self._allocate_iteration(groups, batches)
            self._layouts[layout] = iteration
        rows = [
            batch.addresses(entries, indices)
            for (_, entries), (_, batch) in zip(batches, iteration.batches, strict=True)
        ]
        return _UpdatePlan(parameters, adam, iteration, rows)

    def _allocate_iteration(
        self,
        groups: list[MuonGroup],
        batches: list[tuple[int, list[MuonMatrix]]],
    ) -> _Iteration:
        """Share each group's workspace across mutually exclusive layouts."""
        iteration = _Iteration([])
        offsets = [0] * len(groups)
        for index, entries in batches:
            active = groups[index]
            if index not in self._workspaces:
                self._workspaces[index] = torch.empty(
                    active.matrix_capacity,
                    dtype=torch.float32,
                    device=entries[0].param.device,
                )
            batch = MuonBatch(entries, self._workspaces[index][offsets[index] :])
            iteration.batches.append((active.group, batch))
            offsets[index] += batch.updates.numel()
        return iteration

    def step(
        self,
        signature: tuple[int, ...],
        parameters: tuple[torch.Tensor, ...],
        grads: tuple[torch.Tensor, ...],
        groups: list[dict[str, Any]],
        select: Callable[[int], MuonGroup],
        advance: Callable[[MuonGroup, torch.Tensor | None], None],
        clip: torch.Tensor | None,
        skip: torch.Tensor | None,
    ) -> None:
        """Bind active state on demand and execute an update on its owning device."""
        device = grads[0].device
        with torch.cuda.device(device):
            if signature not in self._plans:
                self._plans[signature] = self._build_plan(
                    [parameters[i] for i in signature],
                    [select(i) for i in range(len(groups))],
                )
                self._initialized.update(signature)
            plan = self._plans[signature]
            pointers = device_table([g.data_ptr() for g in grads], device)
            for active, adam in plan.adam:
                advance(active, skip)
                adam.apply(active, pointers, clip, skip)
            iteration = plan.matrices
            for (group, muon), rows in zip(iteration.batches, plan.rows, strict=True):
                muon.prepare(rows, pointers, clip, group["momentum"], skip)
            torch.autograd.graph.increment_version(plan.parameters)
            if iteration.batches:
                self._iterate(iteration, device, skip)

    def _iterate(
        self, plan: _Iteration, device: torch.device, skip: torch.Tensor | None
    ) -> None:
        def apply() -> None:
            for group, batch in plan.batches:
                batch.apply(group, self._gram, self._standard, skip)

        if not self._use_cuda_graph:
            apply()
            return
        if plan.warmups < self._WARMUP_STEPS:
            plan.warmups += 1
            apply()
            return
        if plan.graph is None:
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
                self._capture_stream = torch.cuda.Stream(device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._graph_pool,
                stream=self._capture_stream,
                capture_error_mode="thread_local",
            ):
                apply()
            plan.graph = graph
        plan.graph.replay()
