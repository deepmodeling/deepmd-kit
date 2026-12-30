# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: ANN001, ANN202
"""Fused cuTile rotate-to-local and radial degree mixing.

One kernel per edge tile gathers the source node features, applies the
block-diagonal Wigner rotation into the edge-aligned frame over the structural
non-zeros only, applies the edge-conditioned radial degree mixing, and writes the
focus-major activation the mixing stack consumes. The rotated pre-mix
intermediate is never materialized.

The backward recomputes the rotation from the inputs. Each block reads
one source node's features and accumulates its gradient in registers over
the corresponding CSR segment.

Arithmetic and parallel layout
------------------------------
The rotation and mixing coefficients are per-edge scalars broadcast over
channels. Both contractions use elementwise tile arithmetic.

In both directions the focus streams are a compile-time loop inside the kernel
rather than a grid axis. As a grid axis they would race in the backward: the
rotation and degree-mixing gradients are shared across focus streams, so every
stream would write the same output element. Carrying them in registers across an
unrolled loop keeps the reduction exact and local.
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

from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
    tile_config,
)

from .codegen import (
    Emitter,
    generated_module,
    kernel_variant,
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

__all__ = ["so2_rotate_mix"]

_HEADER = '''# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generated cuTile rotate-and-mix: lmax={lmax} Cf={cf} F={focus} BE={be}."""

from typing import Annotated

import cuda.tile as ct

BigArray = Annotated[ct.Array, ct.ArrayAnnotation(index_dtype=ct.int64)]
BE = {be}
BS = {bs}
CF = {cf}
CW = {cw}
NODE_STRIDE = {node_stride}
'''


def _generate(
    layout: SO2TileLayout, n_focus: int, block_edges: int, segment_edges: int
) -> str:
    """Return the source of the rotate-and-mix forward and backward kernels."""
    cf = layout.focus_dim
    c_wide = n_focus * cf
    n0, lmax = layout.n_m0, layout.lmax
    n_row = n0 + layout.n_m1
    rotation = Rotation(layout.lmax)

    def emit_coefficients(emit: Emitter) -> None:
        """Load only the structural non-zeros of the reduced rotation."""
        for slot, (_, dense, full) in enumerate(rotation.entries):
            emit(
                f"d{slot} = ct.reshape(ct.load(wigner, (edge, {dense},"
                f" {full}), (BE, 1, 1), padding_mode=ct.PaddingMode.ZERO), (BE, 1))"
            )

    def emit_mixer(emit: Emitter) -> None:
        """Load the compact per-edge degree-mixing kernel."""
        for slot in range(layout.kernel_size):
            emit(
                f"k{slot} = ct.reshape(ct.load(mixer, (edge, {slot}), (BE, 1),"
                " padding_mode=ct.PaddingMode.ZERO), (BE, 1))"
            )

    def emit_rotation(emit: Emitter, focus: int) -> None:
        """Gather one focus stream's source rows and project them onto the reduced rows."""
        emit(f"lane = {focus * cf} + ct.arange(CF, dtype=ct.int32).reshape((1, CF))")
        emit(f"basis = ct.reshape(ct.load(channel, ({focus},), (CF,)), (1, CF))")
        for full in range(layout.dim):
            emit(
                f"x{full} = ct.gather(xnode, base + {full * c_wide} + lane,"
                " check_bounds=False)"
            )
        for reduced in range(n_row):
            emit(
                f"r{reduced} = "
                + " + ".join(
                    f"d{slot} * x{full}" for slot, full in rotation.by_row[reduced]
                )
            )

    # The signs of order one share a compact degree kernel. Its slots are
    # laid out as [input_degree, output_degree] in both directions.
    groups = ((0, n0, 0), (n0, lmax, n0 * n0), (n0 + lmax, lmax, n0 * n0))

    def emit_mix(
        emit: Emitter, basis: str, source: str, target: str, *, transpose: bool
    ) -> None:
        for offset, count, base in groups:
            for row in range(count):
                terms = []
                for col in range(count):
                    inp, out = (row, col) if transpose else (col, row)
                    slot = base + inp * count + out
                    terms.append(f"k{slot} * {source}{offset + col}")
                emit(f"{target}{offset + row} = {basis} * ({' + '.join(terms)})")

    source = [
        _HEADER.format(
            lmax=lmax,
            cf=cf,
            focus=n_focus,
            be=block_edges,
            bs=segment_edges,
            cw=c_wide,
            node_stride=layout.dim * c_wide,
        )
    ]

    # === Forward ===
    emit = Emitter()
    emit("edge = ct.bid(0)")
    emit("srcn = ct.load(srcs, (edge,), (BE,), padding_mode=ct.PaddingMode.ZERO)")
    emit("base = srcn.astype(ct.int64).reshape((BE, 1)) * NODE_STRIDE")
    emit_coefficients(emit)
    emit_mixer(emit)
    for focus in range(n_focus):
        emit("")
        emit(f"# === Focus stream {focus} ===")
        emit_rotation(emit, focus)
        emit_mix(emit, "basis", "r", "y", transpose=False)
        for reduced in range(n_row):
            emit(
                f"ct.store(out, ({focus}, edge, {reduced}),"
                f" ct.reshape(y{reduced}, (1, BE, CF)))"
            )
    source.append(
        emit.render(
            "\n@ct.kernel",
            [
                "def rotate_mix_forward(xnode: BigArray, srcs, wigner: BigArray,",
                "                       mixer: BigArray, channel, out: BigArray):",
                '    """Rotate, mix and store one edge tile."""',
            ],
        )
    )

    # === Backward ===
    emit = Emitter()
    emit("node = ct.bid(0)")
    emit("start = ct.load(row_ptr, (node,), (1,)).item()")
    emit("stop = ct.load(row_ptr, (node + 1,), (1,)).item()")
    for focus in range(n_focus):
        emit(f"basis{focus} = ct.reshape(ct.load(channel, ({focus},), (CF,)), (1, CF))")
        for full in range(layout.dim):
            emit(
                f"xn{focus}_{full} = ct.reshape(ct.load(xnode, (node, {full},"
                f" {focus}, 0), (1, 1, 1, CF)), (1, CF))"
            )
            emit(f"acc{focus}_{full} = ct.zeros((CF,), dtype=ct.float32)")
    emit("for position in range(start, stop, BS):")
    walk = Emitter(emit)
    walk("slot = position + ct.arange(BS, dtype=ct.int32)")
    walk("live = slot < stop")
    walk("entry = ct.gather(order, ct.where(live, slot, stop - 1), check_bounds=False)")
    walk("keep = ct.where(live.reshape((BS, 1)), 1.0, 0.0)")
    # Lanes past the end of a segment are redirected to a scratch row appended to
    # every per-edge output, so a masked store needs no predication support. The
    # scratch index is broadcast into a tile by arithmetic and then narrowed
    # explicitly: selecting directly between operands of different integer widths
    # emits a scalar narrowing that fails tile-compiler verification.
    walk("sink = ct.where(live, entry, (entry * 0 + n_edge).astype(ct.int32))")
    for slot, (_, dense, full) in enumerate(rotation.entries):
        walk(
            f"d{slot} = ct.reshape(ct.load_advanced_indexing(wigner, (entry,"
            f" ct.Slice({dense}, 1), ct.Slice({full}, 1)),"
            " padding_mode=ct.PaddingMode.ZERO), (BS, 1))"
        )
    for slot in range(layout.kernel_size):
        walk(
            f"k{slot} = ct.load_advanced_indexing(mixer, (entry,"
            f" ct.Slice({slot}, 1)), padding_mode=ct.PaddingMode.ZERO)"
        )
    for slot in range(len(rotation.entries)):
        walk(f"gd{slot} = ct.zeros((BS,), dtype=ct.float32)")
    for slot in range(layout.kernel_size):
        walk(f"gk{slot} = ct.zeros((BS,), dtype=ct.float32)")
    for focus in range(n_focus):
        walk("")
        walk(f"# === Focus stream {focus}: replay, then differentiate ===")
        for reduced in range(n_row):
            walk(
                f"r{reduced} = "
                + " + ".join(
                    f"d{slot} * xn{focus}_{full}"
                    for slot, full in rotation.by_row[reduced]
                )
            )
            walk(
                f"g{reduced} = ct.load_advanced_indexing(gout, (entry,"
                f" ct.Slice({(focus * n_row + reduced) * cf}, CF)),"
                " padding_mode=ct.PaddingMode.ZERO) * keep"
            )
        # The mixing is linear in both operands: the kernel gradient is the
        # channel-summed product of the rotated row with the output gradient,
        # and the rotated-row gradient is the kernel-weighted output gradient.
        # Both accumulate across focus streams because both operands are shared.
        for offset, count, base in groups:
            for out in range(count):
                for inp in range(count):
                    slot = base + inp * count + out
                    walk(
                        f"gk{slot} = gk{slot} + ct.sum(r{offset + inp}"
                        f" * basis{focus} * g{offset + out}, axis=1)"
                    )
        emit_mix(walk, f"basis{focus}", "g", "h", transpose=True)
        for slot, (reduced, _, full) in enumerate(rotation.entries):
            walk(f"gd{slot} = gd{slot} + ct.sum(h{reduced} * xn{focus}_{full}, axis=1)")
        for full in range(layout.dim):
            terms = " + ".join(
                f"d{slot} * h{reduced}" for slot, reduced in rotation.by_full[full]
            )
            walk(f"acc{focus}_{full} = acc{focus}_{full} + ct.sum({terms}, axis=0)")
    walk("")
    walk("# === Per-edge gradients, complete once every focus stream is folded in ===")
    for slot, (_, dense, full) in enumerate(rotation.entries):
        walk(
            f"ct.store_advanced_indexing(gwigner, (sink,"
            f" ct.Slice({dense}, 1), ct.Slice({full}, 1)),"
            f" ct.reshape(gd{slot}, (BS, 1, 1)))"
        )
    for slot in range(layout.kernel_size):
        walk(
            f"ct.store_advanced_indexing(gmixer, (sink, ct.Slice({slot}, 1)),"
            f" ct.reshape(gk{slot}, (BS, 1)))"
        )
    emit("")
    for focus in range(n_focus):
        for full in range(layout.dim):
            emit(
                f"ct.store(gx, (node, {full}, {focus}, 0),"
                f" ct.reshape(acc{focus}_{full}, (1, 1, 1, CF)))"
            )
    source.append(
        emit.render(
            "\n@ct.kernel",
            [
                "def rotate_mix_backward(xnode: BigArray, order, row_ptr,",
                "                        wigner: BigArray, mixer: BigArray, channel,",
                "                        gout: BigArray, gx: BigArray,",
                "                        gwigner: BigArray, gmixer: BigArray,",
                "                        n_edge: ct.ScalarInt64):",
                '    """Differentiate one source node\'s edges and reduce onto it.',
                "",
                "        The walk is source major so every edge of a segment shares one",
                "        source node: its features are read once instead of once per",
                "        edge, and the node gradient is reduced in registers, which",
                "        removes the per-edge intermediate the separate segmented",
                "        reduction would otherwise have to write and read back.",
                '        """',
            ],
        )
    )
    return "".join(source)


@lru_cache
def _module(
    layout: SO2TileLayout, n_focus: int, block_edges: int, segment_edges: int
) -> ModuleType:
    stem = (
        f"sezm_rotmix_l{layout.lmax}_c{layout.focus_dim}_f{n_focus}"
        f"_b{block_edges}_s{segment_edges}"
    )
    return generated_module(
        stem, _generate(layout, n_focus, block_edges, segment_edges)
    )


def _validate_wigner(wigner: Tensor, layout: SO2TileLayout) -> None:
    """Check that ``wigner`` carries dense blocks covering ``layout.dim``."""
    if wigner.ndim != 3 or wigner.shape[1] < layout.dim or wigner.shape[2] < layout.dim:
        raise ValueError(
            "expected Wigner blocks with shape (E, D_w, D_w) and "
            f"D_w >= {layout.dim}, got {tuple(wigner.shape)}"
        )


def _launch_forward(
    x: Tensor,
    src: Tensor,
    wigner: Tensor,
    mixer: Tensor,
    channel: Tensor,
    layout: SO2TileLayout,
    n_focus: int,
) -> Tensor:
    """Rotate the source features into the edge frame and apply the degree mixing.

    Parameters
    ----------
    x : Tensor
        Node features, ``(N, D, C_wide)``.
    src : Tensor
        Source node of each edge, ``(E,)``.
    wigner : Tensor
        Block-diagonal Wigner-D per edge, ``(E, D_w, D_w)`` with ``D_w >= D``.
    mixer : Tensor
        Compact per-edge degree-mixing kernel, ``(E, kernel_size)``.
    channel : Tensor
        Channel basis of the mixer, ``(C_wide,)``.
    layout : SO2TileLayout
        Configuration geometry.
    n_focus : int
        Number of focus streams.

    Returns
    -------
    Tensor
        Focus-major activation ``(F, E, ROW)``.
    """
    _validate_wigner(wigner, layout)
    n_edge = src.shape[0]
    out = x.new_empty((n_focus, n_edge, layout.row))
    if n_edge == 0:
        return out
    config = tile_config("rotate_mix_fwd", layout.key, device=x.device)
    segment_tile = tile_config("rotate_mix_bwd", layout.key, device=x.device).tile
    module = _module(layout, n_focus, config.tile, segment_tile)
    ct.launch(
        torch.cuda.current_stream(x.device),
        (math.ceil(n_edge / config.tile),),
        kernel_variant(module.rotate_mix_forward, **config.hints),
        (x.reshape(-1), src.to(torch.int32), wigner, mixer, channel, out),
    )
    return out


def _launch_backward(
    grad_out: Tensor,
    x: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    wigner: Tensor,
    mixer: Tensor,
    channel: Tensor,
    layout: SO2TileLayout,
    n_focus: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the node feature, rotation and degree-mixing gradients.

    Parameters
    ----------
    grad_out : Tensor
        Gradient of the focus-major activation, ``(F, E, ROW)``.
    x : Tensor
        Node features, ``(N, D, C_wide)``.
    order : Tensor
        Edge indices sorted by source node, ``(E,)``.
    row_ptr : Tensor
        Source CSR offsets, ``(N + 1,)``.
    wigner, mixer, channel : Tensor
        The forward operands.
    layout : SO2TileLayout
        Configuration geometry.
    n_focus : int
        Number of focus streams.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Node gradient ``(N, D, C_wide)``, rotation gradient ``(E, D_w, D_w)`` on
        its structural support, and degree-mixing gradient ``(E, kernel_size)``.
    """
    _validate_wigner(wigner, layout)
    n_edge = mixer.shape[0]
    n_node = row_ptr.shape[0] - 1
    if n_node == 0 or n_edge == 0:
        return (
            x.new_zeros((n_node, layout.dim, n_focus * layout.focus_dim)),
            wigner.new_zeros(wigner.shape),
            mixer.new_zeros(mixer.shape),
        )
    grad_x = x.new_empty((n_node, layout.dim, n_focus, layout.focus_dim))
    # One scratch row absorbs the writes of the lanes that overrun a segment.
    grad_wigner = wigner.new_zeros((n_edge + 1, wigner.shape[1], wigner.shape[2]))
    grad_mixer = mixer.new_empty((n_edge + 1, layout.kernel_size))
    config = tile_config("rotate_mix_bwd", layout.key, device=x.device)
    edge_tile = tile_config("rotate_mix_fwd", layout.key, device=x.device).tile
    module = _module(layout, n_focus, edge_tile, config.tile)
    ct.launch(
        torch.cuda.current_stream(x.device),
        (n_node,),
        kernel_variant(module.rotate_mix_backward, **config.hints),
        (
            x.view(x.shape[0], layout.dim, n_focus, layout.focus_dim),
            order.to(torch.int32),
            row_ptr.to(torch.int32),
            wigner,
            mixer,
            channel,
            grad_out.permute(1, 0, 2).reshape(n_edge, -1),
            grad_x,
            grad_wigner,
            grad_mixer,
            n_edge,
        ),
    )
    return (
        grad_x.reshape(n_node, layout.dim, n_focus * layout.focus_dim),
        grad_wigner[:n_edge],
        grad_mixer[:n_edge],
    )


@torch.library.custom_op("sezm_cutile::rotate_mix", mutates_args=())
def _rotate_mix_op(
    x: Tensor,
    src: Tensor,
    wigner: Tensor,
    mixer: Tensor,
    channel: Tensor,
    lmax: int,
    focus_dim: int,
    n_focus: int,
) -> Tensor:
    layout = SO2TileLayout(lmax=lmax, focus_dim=focus_dim)
    return _launch_forward(
        x.contiguous(),
        src,
        wigner,
        mixer.contiguous(),
        channel.contiguous(),
        layout,
        n_focus,
    )


@_rotate_mix_op.register_fake
def _(x, src, wigner, mixer, channel, lmax, focus_dim, n_focus):
    return x.new_empty((n_focus, src.shape[0], (3 * lmax + 1) * focus_dim))


@torch.library.custom_op("sezm_cutile::rotate_mix_bwd", mutates_args=())
def _rotate_mix_bwd_op(
    grad_out: Tensor,
    x: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    wigner: Tensor,
    mixer: Tensor,
    channel: Tensor,
    lmax: int,
    focus_dim: int,
    n_focus: int,
) -> tuple[Tensor, Tensor, Tensor]:
    layout = SO2TileLayout(lmax=lmax, focus_dim=focus_dim)
    return _launch_backward(
        grad_out,
        x.contiguous(),
        order,
        row_ptr,
        wigner,
        mixer.contiguous(),
        channel.contiguous(),
        layout,
        n_focus,
    )


@_rotate_mix_bwd_op.register_fake
def _(grad_out, x, order, row_ptr, wigner, mixer, channel, lmax, focus_dim, n_focus):
    return (
        torch.empty_like(x),
        torch.empty_like(wigner),
        torch.empty_like(mixer),
    )


def _rotate_mix_setup(ctx, inputs, output):
    x, src, wigner, mixer, channel, lmax, focus_dim, n_focus = inputs
    ctx.save_for_backward(x, src, wigner, mixer, channel)
    ctx.meta = (lmax, focus_dim, n_focus)


def _rotate_mix_backward_rule(ctx, grad_out):
    x, src, wigner, mixer, channel = ctx.saved_tensors
    lmax, focus_dim, n_focus = ctx.meta
    # Only the backward consumes the source CSR view.
    order, row_ptr = edge_csr(src, x.shape[0])
    grad_x, grad_wigner, grad_mixer = _rotate_mix_bwd_op(
        grad_out, x, order, row_ptr, wigner, mixer, channel, lmax, focus_dim, n_focus
    )
    return grad_x, None, grad_wigner, grad_mixer, None, None, None, None


_rotate_mix_op.register_autograd(
    _rotate_mix_backward_rule, setup_context=_rotate_mix_setup
)


def so2_rotate_mix(
    x: Tensor,
    src: Tensor,
    wigner: Tensor,
    mixer: Tensor,
    channel: Tensor,
    lmax: int,
    focus_dim: int,
    n_focus: int,
) -> Tensor:
    """Rotate the source features into the edge frame and mix the degrees."""
    return _rotate_mix_op(x, src, wigner, mixer, channel, lmax, focus_dim, n_focus)
