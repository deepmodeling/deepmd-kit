# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: ANN001, ANN202
"""Fused cuTile attention aggregation for the SO(2) message.

The forward folds four stages into one destination-segmented pass: the
block-diagonal inverse rotation back to the global frame, the inverse-rotation
degree rescale, the per-edge envelope-gated softmax weight, and the reduction
onto the destination node. Neither the rotated-back message nor the weighted
value is written to DRAM.

The forward grid is one block per destination node walking that node's CSR
segment, which is deterministic and avoids the atomic scatter that would
serialize on the order of a hundred colliding edges per atom. The backward
pass reads the destination index of each edge and needs no CSR traversal.
"""

from __future__ import (
    annotations,
)

import math
from functools import (
    lru_cache,
)
from typing import (
    TYPE_CHECKING,
)

import torch
from torch import (
    Tensor,
)

from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
    tile_config,
)

from .codegen import (
    Emitter,
    generated_module,
    kernel_variant,
    next_pow2,
)
from .indexing import (
    Rotation,
    SO2TileLayout,
)

if TYPE_CHECKING:
    from types import (
        ModuleType,
    )

if CUTILE_AVAILABLE:
    import cuda.tile as ct

__all__ = ["flash_atten_aggregate", "flash_layout_supported"]


def flash_layout_supported(focus_dim: int, n_head: int) -> bool:
    """Each tile holds one full focus divided into equal attention heads."""
    return (
        focus_dim > 0
        and focus_dim == next_pow2(focus_dim)
        and n_head > 0
        and focus_dim % n_head == 0
    )


_HEADER = '''# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generated cuTile attention aggregation: lmax={lmax} Cf={cf} F={focus} H={heads}."""

from typing import Annotated

import cuda.tile as ct

BigArray = Annotated[ct.Array, ct.ArrayAnnotation(index_dtype=ct.int64)]
BE = {be}
BS = {bs}
CF = {cf}
CW = {cw}
ROW = {row}
'''


def _generate(
    layout: SO2TileLayout,
    n_focus: int,
    n_head: int,
    block_edges: int,
    segment_edges: int,
) -> str:
    """Return the source of the aggregation forward and backward kernels."""
    cf = layout.focus_dim
    c_wide = n_focus * cf
    head_dim = cf // n_head
    n_row = layout.n_m0 + layout.n_m1
    rotation = Rotation(layout.lmax)

    source = [
        _HEADER.format(
            lmax=layout.lmax,
            cf=cf,
            focus=n_focus,
            heads=n_head,
            be=block_edges,
            bs=segment_edges,
            cw=c_wide,
            row=layout.row,
        )
    ]

    def emit_coefficients(emit: Emitter, width: str, *, contiguous: bool) -> None:
        """Load the transposed rotation coefficients of one edge tile."""
        for slot, (_, dense, full) in enumerate(rotation.entries):
            if contiguous:
                emit(
                    f"d{slot} = ct.reshape(ct.load(wigner_t, (edge, {full}, {dense}),"
                    f" ({width}, 1, 1), padding_mode=ct.PaddingMode.ZERO),"
                    f" ({width}, 1))"
                )
            else:
                emit(
                    f"d{slot} = ct.reshape(ct.load_advanced_indexing(wigner_t,"
                    f" (entry, ct.Slice({full}, 1), ct.Slice({dense}, 1)),"
                    f" padding_mode=ct.PaddingMode.ZERO), ({width}, 1))"
                )

    def emit_head_masks(emit: Emitter) -> None:
        if n_head == 1:
            return
        for head in range(n_head):
            lo, hi = head * head_dim, (head + 1) * head_dim
            emit(
                f"head{head} = ct.where("
                f"(ct.arange(CF, dtype=ct.int32) >= {lo})"
                f" & (ct.arange(CF, dtype=ct.int32) < {hi}), 1.0, 0.0"
                ").reshape((1, CF))"
            )

    def head_weight(focus: int, width: str) -> str:
        """Broadcast a single head or restrict each weight to its channels."""
        parts = [
            f"ct.reshape(ct.load_advanced_indexing(alpha, (entry,"
            f" ct.Slice({focus * n_head + head}, 1)),"
            f" padding_mode=ct.PaddingMode.ZERO), ({width}, 1))"
            for head in range(n_head)
        ]
        if n_head == 1:
            return parts[0]
        return " + ".join(f"{part} * head{head}" for head, part in enumerate(parts))

    def emit_local_rows(emit: Emitter, focus: int) -> None:
        for reduced in range(n_row):
            emit(
                f"v{reduced} = ct.load_advanced_indexing(xlocal,"
                f" (entry, ct.Slice({focus * n_row * cf + reduced * cf}, CF)),"
                " padding_mode=ct.PaddingMode.ZERO)"
            )

    # === Forward: one block per destination node ===
    emit = Emitter()
    emit("node = ct.bid(0)")
    emit("start = ct.load(row_ptr, (node,), (1,)).item()")
    emit("stop = ct.load(row_ptr, (node + 1,), (1,)).item()")
    emit_head_masks(emit)
    for full in range(layout.dim):
        emit(f"scale{full} = ct.load(rescale, ({full},), (1,)).item()")
    for focus in range(n_focus):
        for full in range(layout.dim):
            emit(f"acc{focus}_{full} = ct.zeros((CF,), dtype=ct.float32)")
    emit("for position in range(start, stop, BS):")
    inner = Emitter(emit)
    inner("slot = position + ct.arange(BS, dtype=ct.int32)")
    inner("live = slot < stop")
    inner(
        "entry = ct.gather(order, ct.where(live, slot, stop - 1), check_bounds=False)"
    )
    emit_coefficients(inner, "BS", contiguous=False)
    for focus in range(n_focus):
        weight = head_weight(focus, "BS")
        inner(f"weight = ct.where(live.reshape((BS, 1)), {weight}, 0.0)")
        emit_local_rows(inner, focus)
        for full in range(layout.dim):
            terms = " + ".join(
                f"d{slot} * v{reduced}" for slot, reduced in rotation.by_full[full]
            )
            inner(
                f"acc{focus}_{full} = acc{focus}_{full} + ct.sum(({terms}) * weight,"
                f" axis=0) * scale{full}"
            )
    for focus in range(n_focus):
        for full in range(layout.dim):
            emit(
                f"ct.store(out, (node, {full}, {focus}, 0),"
                f" ct.reshape(acc{focus}_{full}, (1, 1, 1, CF)))"
            )
    source.append(
        emit.render(
            "\n@ct.kernel",
            [
                "def flash_forward(xlocal: BigArray, wigner_t: BigArray, rescale, alpha,",
                "                  order, row_ptr, out: BigArray):",
                '    """Rotate back, weight and reduce one destination node."""',
            ],
        )
    )

    # === Backward: one block per edge tile ===
    emit = Emitter()
    emit("edge = ct.bid(0)")
    emit("entry = edge * BE + ct.arange(BE, dtype=ct.int32)")
    emit("dstn = ct.load(dsts, (edge,), (BE,), padding_mode=ct.PaddingMode.ZERO)")
    emit_head_masks(emit)
    for full in range(layout.dim):
        emit(f"scale{full} = ct.load(rescale, ({full},), (1,)).item()")
    emit_coefficients(emit, "BE", contiguous=True)
    for focus in range(n_focus):
        emit("")
        emit(f"# === Focus stream {focus} ===")
        emit(f"weight = {head_weight(focus, 'BE')}")
        for full in range(layout.dim):
            emit(
                f"g{full} = ct.load_advanced_indexing(gout,"
                f" (dstn, ct.Slice({(full * n_focus + focus) * cf}, CF)),"
                f" padding_mode=ct.PaddingMode.ZERO) * scale{full}"
            )
        emit_local_rows(emit, focus)
        # The message is linear in the local feature, in the rotation and in the
        # weight, so each gradient is the product of the other two contracted
        # over the axes it does not carry.
        for reduced in range(n_row):
            terms = " + ".join(
                f"d{slot} * g{full}" for slot, full in rotation.by_row[reduced]
            )
            emit(
                f"ct.store_advanced_indexing(gxlocal,"
                f" (entry, ct.Slice({focus * n_row * cf + reduced * cf}, CF)),"
                f" weight * ({terms}))"
            )
        for slot, (reduced, _, full) in enumerate(rotation.entries):
            emit(f"gd{slot}_{focus} = ct.sum(weight * g{full} * v{reduced}, axis=1)")
        for head in range(n_head):
            # The weight gradient contracts the rotated-back message against the
            # output gradient over the channels this head owns.
            span = "" if n_head == 1 else f" * head{head}"
            terms = " + ".join(
                "ct.sum(g{} * ({}){}, axis=1)".format(
                    full,
                    " + ".join(
                        f"d{slot} * v{reduced}"
                        for slot, reduced in rotation.by_full[full]
                    ),
                    span,
                )
                for full in range(layout.dim)
            )
            emit(
                f"ct.store(galpha, (edge, {focus}, {head}),"
                f" ct.reshape({terms}, (BE, 1, 1)))"
            )
    emit("")
    emit("# === Rotation gradient, summed over the focus streams that share it ===")
    for slot, (_, dense, full) in enumerate(rotation.entries):
        total = " + ".join(f"gd{slot}_{focus}" for focus in range(n_focus))
        emit(
            f"ct.store(gwigner_t, (edge, {full}, {dense}),"
            f" ct.reshape({total}, (BE, 1, 1)))"
        )
    source.append(
        emit.render(
            "\n@ct.kernel",
            [
                "def flash_backward(xlocal: BigArray, wigner_t: BigArray, rescale, alpha,",
                "                   dsts, gout: BigArray, gxlocal: BigArray,",
                "                   gwigner_t: BigArray, galpha):",
                '    """Emit the local-feature, rotation and attention-weight gradients."""',
            ],
        )
    )
    return "".join(source)


@lru_cache
def _module(
    layout: SO2TileLayout,
    n_focus: int,
    n_head: int,
    block_edges: int,
    segment_edges: int,
) -> ModuleType:
    """Return the generated module for the resolved forward and backward tiles.

    Both tiles size the same module, so a change to either regenerates it; the
    source digest keeps the two variants distinct in the cache.
    """
    stem = (
        f"sezm_flash_l{layout.lmax}_c{layout.focus_dim}"
        f"_f{n_focus}_h{n_head}_b{block_edges}_s{segment_edges}"
    )
    return generated_module(
        stem,
        _generate(layout, n_focus, n_head, block_edges, segment_edges),
    )


def _validate_wigner(wigner_t: Tensor, layout: SO2TileLayout) -> None:
    """Check that ``wigner_t`` carries dense blocks covering ``layout.dim``."""
    if (
        wigner_t.ndim != 3
        or wigner_t.shape[1] < layout.dim
        or wigner_t.shape[2] < layout.dim
    ):
        raise ValueError(
            "expected transposed Wigner blocks with shape (E, D_w, D_w) and "
            f"D_w >= {layout.dim}, got {tuple(wigner_t.shape)}"
        )


def _launch_forward(
    x_local: Tensor,
    wigner_t: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    layout: SO2TileLayout,
    n_focus: int,
    n_head: int,
) -> Tensor:
    """Rotate back, weight by the attention softmax and reduce onto destinations.

    Parameters
    ----------
    x_local : Tensor
        Per-focus local features, ``(E, F, D_m, Cf)``.
    wigner_t : Tensor
        Transposed block-diagonal Wigner-D per edge, ``(E, D_w, D_w)`` with
        ``D_w >= D``.
    rescale : Tensor
        Inverse-rotation scale on the compute device, one per full-basis row.
    alpha : Tensor
        Envelope-gated softmax weight, ``(E, F, H)``.
    order : Tensor
        Edge indices sorted by destination, ``(E,)``.
    row_ptr : Tensor
        Destination CSR offsets, ``(N + 1,)``.
    layout : SO2TileLayout
        Configuration geometry.
    n_focus, n_head : int
        Focus stream and attention head counts.

    Returns
    -------
    Tensor
        Ungated aggregate ``(N, D, C_wide)``.
    """
    _validate_wigner(wigner_t, layout)
    n_node = row_ptr.shape[0] - 1
    n_edge = x_local.shape[0]
    if n_node == 0 or n_edge == 0:
        return x_local.new_zeros((n_node, layout.dim, n_focus * layout.focus_dim))
    out = x_local.new_empty((n_node, layout.dim, n_focus, layout.focus_dim))
    config = tile_config("flash_fwd", layout.key, device=x_local.device)
    block_edges = tile_config("flash_bwd", layout.key, device=x_local.device).tile
    module = _module(layout, n_focus, n_head, block_edges, config.tile)
    ct.launch(
        torch.cuda.current_stream(x_local.device),
        (n_node,),
        kernel_variant(module.flash_forward, **config.hints),
        (
            x_local.reshape(n_edge, -1),
            wigner_t,
            rescale,
            alpha.reshape(n_edge, -1),
            order.to(torch.int32),
            row_ptr.to(torch.int32),
            out,
        ),
    )
    return out.reshape(n_node, layout.dim, n_focus * layout.focus_dim)


def _launch_backward(
    grad_out: Tensor,
    x_local: Tensor,
    wigner_t: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    dst: Tensor,
    layout: SO2TileLayout,
    n_focus: int,
    n_head: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the local-feature, rotation and attention-weight gradients."""
    _validate_wigner(wigner_t, layout)
    n_edge = x_local.shape[0]
    grad_local = torch.empty_like(x_local)
    grad_wigner = torch.zeros_like(wigner_t)
    grad_alpha = torch.empty_like(alpha)
    if n_edge == 0:
        return grad_local, grad_wigner, grad_alpha
    config = tile_config("flash_bwd", layout.key, device=x_local.device)
    segment_edges = tile_config("flash_fwd", layout.key, device=x_local.device).tile
    module = _module(layout, n_focus, n_head, config.tile, segment_edges)
    ct.launch(
        torch.cuda.current_stream(x_local.device),
        (math.ceil(n_edge / config.tile),),
        kernel_variant(module.flash_backward, **config.hints),
        (
            x_local.reshape(n_edge, -1),
            wigner_t,
            rescale,
            alpha.reshape(n_edge, -1),
            dst.to(torch.int32),
            grad_out.reshape(grad_out.shape[0], -1),
            grad_local.reshape(n_edge, -1),
            grad_wigner,
            grad_alpha,
        ),
    )
    return grad_local, grad_wigner, grad_alpha


@torch.library.custom_op("sezm_cutile::flash_atten_aggregate", mutates_args=())
def _flash_op(
    x_local: Tensor,
    wigner_dt: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> Tensor:
    n_focus, focus_dim = x_local.shape[1], x_local.shape[3]
    layout = SO2TileLayout(lmax=lmax, focus_dim=focus_dim)
    return _launch_forward(
        x_local.contiguous(),
        wigner_dt,
        rescale,
        alpha.contiguous(),
        order.contiguous(),
        row_ptr.contiguous(),
        layout,
        n_focus,
        n_head,
    )


@_flash_op.register_fake
def _(x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head):
    n_focus, focus_dim = x_local.shape[1], x_local.shape[3]
    return x_local.new_empty(
        (row_ptr.shape[0] - 1, (lmax + 1) ** 2, n_focus * focus_dim)
    )


@torch.library.custom_op("sezm_cutile::flash_atten_aggregate_bwd", mutates_args=())
def _flash_bwd_op(
    grad_out: Tensor,
    x_local: Tensor,
    wigner_dt: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> tuple[Tensor, Tensor, Tensor]:
    n_focus, focus_dim = x_local.shape[1], x_local.shape[3]
    layout = SO2TileLayout(lmax=lmax, focus_dim=focus_dim)
    return _launch_backward(
        grad_out.contiguous(),
        x_local.contiguous(),
        wigner_dt,
        rescale,
        alpha.contiguous(),
        dst,
        layout,
        n_focus,
        n_head,
    )


@_flash_bwd_op.register_fake
def _(grad_out, x_local, wigner_dt, rescale, alpha, dst, lmax, n_head):
    return (
        torch.empty_like(x_local),
        torch.empty_like(wigner_dt),
        torch.empty_like(alpha),
    )


def _flash_setup(ctx, inputs, output):
    x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head = inputs
    ctx.save_for_backward(x_local, wigner_dt, rescale, alpha, dst)
    ctx.meta = (lmax, n_head)


def _flash_backward_rule(ctx, grad_out):
    x_local, wigner_dt, rescale, alpha, dst = ctx.saved_tensors
    lmax, n_head = ctx.meta
    grad_local, grad_wigner, grad_alpha = _flash_bwd_op(
        grad_out, x_local, wigner_dt, rescale, alpha, dst, lmax, n_head
    )
    return grad_local, grad_wigner, None, grad_alpha, None, None, None, None, None


_flash_op.register_autograd(_flash_backward_rule, setup_context=_flash_setup)


def flash_atten_aggregate(
    x_local: Tensor,
    wigner_dt: Tensor,
    rescale: Tensor,
    alpha: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    lmax: int,
    n_head: int,
) -> Tensor:
    """Rotate back, weight by the attention softmax and reduce onto destinations.

    ``order`` and ``row_ptr`` are the destination CSR view the step builds once
    and every segment consumer shares.
    """
    return _flash_op(
        x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head
    )
